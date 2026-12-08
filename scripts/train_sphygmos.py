"""SphygmosNet empirical training runner: single experiment train + evaluation protocol.

GPU-resident training loop (dataset fits in T4 memory as tensors), AdamW with
warmup+cosine schedule, optional AMP, batch augmentation on-device, early stopping
on validation macro F1. After training: patient-CV class-multiplier tuning on val,
then evaluation on MIT-BIH DS2 strict test, INCART, and optionally EDB, saving raw
probability arrays per cohort for downstream paired-bootstrap analysis.

Usage:
  python scripts/train_sphygmos.py --variant canonical --aug light --fusion 1 \
      --loss sqrt_inverse --label-smoothing 0.05 --epochs 60 --seed 42 \
      --outdir artifacts/sphygmos/canonical_s42
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ecg_classifier.data.dataset import _concat_partitions, load_partition, prepare_datasets
from ecg_classifier.data.fusion_synthesis import synthesize_same_record_fusion
from ecg_classifier.evaluation.alarm_metrics import compute_alarm_rates
from ecg_classifier.evaluation.evaluate import _ec57_summary, compute_ec57_record_average
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.evaluation.thresholds import tune_class_multipliers_patient_cv
from ecg_classifier.data.streaming import build_streaming_partition
from ecg_classifier.models.cnn1d import ECGCNN1D
from ecg_classifier.models.sphygmosnet import SphygmosConfig, SphygmosNet
from ecg_classifier.training.augment import augment_batch, augment_nstdb_batch, load_nstdb_noise_tensors
from ecg_classifier.training.losses import compute_class_weights
from ecg_classifier.training.train import set_global_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("train_sphygmos")

VARIANTS: dict[str, dict[str, Any]] = {
    # Canonical SphygmosNet-1M: k=3 blocks, dilations widen receptive field, ~1.04M params
    "canonical": dict(
        kind="sphygmos",
        cfg=SphygmosConfig(
            stage_widths=(64, 96, 128, 160),
            stage_depths=(2, 3, 3, 2),
            stage_dilations=((1, 2), (1, 2, 4), (1, 2, 4), (1, 2)),
            block_kernel=3,
        ),
    ),
    # Wide-kernel variant: k=5 blocks, narrower widths, ~1.15M params
    "widek5": dict(
        kind="sphygmos",
        cfg=SphygmosConfig(
            stage_widths=(48, 80, 112, 144),
            stage_depths=(2, 2, 3, 2),
            stage_dilations=((1, 2), (1, 2), (1, 2, 4), (1, 2)),
            block_kernel=5,
        ),
    ),
    # Deep-narrow variant: more depth, less width, k=3
    "deepnarrow": dict(
        kind="sphygmos",
        cfg=SphygmosConfig(
            stage_widths=(48, 72, 96, 128),
            stage_depths=(3, 3, 4, 3),
            stage_dilations=((1, 2, 4), (1, 2, 4), (1, 2, 4, 8), (1, 2, 4)),
            block_kernel=3,
        ),
    ),
    # Control: the existing wave-2 CNN architecture trained with the SAME modern protocol.
    "control_cnn": dict(kind="ecgcnn"),
}


def build_model(variant: str, num_aux: int = 9) -> torch.nn.Module:
    spec = VARIANTS[variant]
    if spec["kind"] == "sphygmos":
        base = spec["cfg"]
        if num_aux != base.num_aux:
            from dataclasses import replace as dc_replace

            cfg = dc_replace(base, num_aux=num_aux)
        else:
            cfg = base
        return SphygmosNet(cfg)
    return ECGCNN1D(
        num_classes=4,
        channels=(16, 32, 64),
        kernel_sizes=(7, 5, 3),
        dropout=0.3,
        num_rr_features=num_aux,
        in_channels=2,
    )


def model_config_payload(variant: str, model: torch.nn.Module) -> dict[str, Any]:
    spec = VARIANTS[variant]
    if spec["kind"] == "sphygmos":
        assert isinstance(model, SphygmosNet)
        return {"model_type": "sphygmosnet", "sphygmos_config": model.config.as_dict()}
    assert isinstance(model, ECGCNN1D)
    return {"model_type": "ecgcnn1d", "model_config": model.model_config()}


def load_arrays(part) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = part.waveform_tensor_array(use_template_channel=True).astype(np.float32)
    aux = part.aux_feature_array(use_template_scalars=True).astype(np.float32)
    return x, aux, part.y.astype(np.int64)


@torch.no_grad()
def infer_probs(
    model: torch.nn.Module,
    x: torch.Tensor,
    aux: torch.Tensor,
    batch_size: int = 1024,
    device: torch.device | None = None,
) -> np.ndarray:
    model.eval()
    dev = device or x.device
    outs: list[np.ndarray] = []
    for i in range(0, x.shape[0], batch_size):
        xb = x[i : i + batch_size].to(dev, non_blocking=True)
        ab = aux[i : i + batch_size].to(dev, non_blocking=True)
        logits = model(xb, ab)
        outs.append(F.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def evaluate_cohort(
    model: torch.nn.Module,
    part,
    multipliers: np.ndarray,
    device: torch.device,
    tag: str,
    max_beats: int = 0,
) -> dict[str, Any]:
    if max_beats > 0:
        part = type(part)(
            X=part.X[:max_beats], y=part.y[:max_beats], record_ids=part.record_ids[:max_beats],
            subject_ids=part.subject_ids[:max_beats], r_peaks=part.r_peaks[:max_beats],
            raw_symbols=part.raw_symbols[:max_beats], rr_features=part.rr_features[:max_beats],
            template_residuals=part.template_residuals[:max_beats],
            template_scalars=part.template_scalars[:max_beats],
        )
    x_np, aux_np, y = load_arrays(part)
    x = torch.from_numpy(x_np)
    aux = torch.from_numpy(aux_np)
    probs = infer_probs(model, x, aux, device=device)
    y_pred = np.argmax(probs * multipliers[None, :], axis=1).astype(np.int64)
    y_pred_raw = np.argmax(probs, axis=1).astype(np.int64)
    m_tuned = compute_classification_metrics(y, y_pred)
    m_raw = compute_classification_metrics(y, y_pred_raw)
    return {
        "metrics_tuned": m_tuned,
        "metrics_raw": m_raw,
        "ec57_tuned": _ec57_summary(m_tuned),
        "ec57_record_average": compute_ec57_record_average(y, y_pred, part.record_ids),
        "alarm_tuned": compute_alarm_rates(y, y_pred, part.r_peaks, part.record_ids, fs=360.0),
        "probs": probs,
        "y_pred_tuned": y_pred,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="canonical", choices=list(VARIANTS.keys()))
    ap.add_argument("--aug", default="light", choices=["none", "light", "strong"])
    ap.add_argument("--noise-aug", type=float, default=0.0,
                    help="probability of adding a real NSTDB noise segment per beat (0=off); SNR uniform in [0,24] dB")
    ap.add_argument("--nstdb-dir", default="data/raw/nstdb")
    ap.add_argument("--fusion", type=int, default=1, help="use same-record fusion synthesis (1) or not (0)")
    ap.add_argument("--loss", default="sqrt_inverse", choices=["sqrt_inverse", "focal_sqrt_inverse", "unweighted"])
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--early-stopping-patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--eval-edb", type=int, default=0)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--contract", default="offline", choices=["offline", "streaming"],
                    help="offline: 256-sample windows + 9 aux; streaming: strict causal 108-sample + 7 aux")
    ap.add_argument("--max-train-beats", type=int, default=0, help="debug: cap train beats (0=all)")
    ap.add_argument("--max-eval-beats", type=int, default=0, help="debug: cap eval beats per cohort (0=all)")
    args = ap.parse_args()

    set_global_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    use_amp = bool(args.amp) and device.type == "cuda"

    noise_bank = None
    if args.noise_aug > 0.0:
        noise_bank = load_nstdb_noise_tensors(args.nstdb_dir, device)
        logger.info("NSTDB noise augmentation enabled: p=%.2f types=%s", args.noise_aug, sorted(noise_bank))
    logger.info("device=%s amp=%s variant=%s aug=%s fusion=%d seed=%d", device, use_amp, args.variant, args.aug, args.fusion, args.seed)

    t_data0 = time.perf_counter()
    from ecg_classifier.config import load_config

    cfg = load_config("configs/default.yaml")
    mitdb_parts, _ = prepare_datasets(cfg, force_reprocess=False, download_if_missing=False)
    svdb_part = load_partition(Path("data/processed/svdb.npz"))
    incart_part = load_partition(Path("data/processed/incartdb.npz"))
    base_train = _concat_partitions([mitdb_parts["train"], svdb_part], window_len=cfg.data.window_length)
    if args.fusion:
        train_part = synthesize_same_record_fusion(base_train, target_count=2000, seed=args.seed)
    else:
        train_part = base_train

    num_aux = 9
    if args.contract == "streaming":
        train_part = build_streaming_partition(train_part)
        mitdb_parts = dict(mitdb_parts)
        mitdb_parts["val"] = build_streaming_partition(mitdb_parts["val"])
        mitdb_parts["test"] = build_streaming_partition(mitdb_parts["test"])
        incart_part = build_streaming_partition(incart_part)
        num_aux = 7
        logger.info("streaming contract: 108-sample causal windows, 7 aux features")
    logger.info("train beats=%d (fusion=%d) in %.1fs", len(train_part.y), args.fusion, time.perf_counter() - t_data0)

    xtr, auxtr, ytr = load_arrays(train_part)
    if args.max_train_beats > 0:
        rng = np.random.default_rng(0)
        idx = rng.permutation(xtr.shape[0])[: args.max_train_beats]
        xtr, auxtr, ytr = xtr[idx], auxtr[idx], ytr[idx]
    xva, auxva, yva = load_arrays(mitdb_parts["val"])

    xtr_t = torch.from_numpy(xtr).to(device)
    auxtr_t = torch.from_numpy(auxtr).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    xva_t = torch.from_numpy(xva).to(device)
    auxva_t = torch.from_numpy(auxva).to(device)

    model = build_model(args.variant, num_aux=num_aux).to(device)
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("trainable parameters: %s", f"{nparams:,}")

    weights = compute_class_weights(ytr, num_classes=4, strategy=args.loss if args.loss != "unweighted" else "unweighted")
    if args.loss == "focal_sqrt_inverse":
        from ecg_classifier.training.losses import FocalLoss

        criterion = FocalLoss(weight=weights.to(device) if weights is not None else None, gamma=2.0)
    elif weights is not None:
        criterion = torch.nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=args.label_smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n = xtr_t.shape[0]
    steps_per_epoch = (n + args.batch_size - 1) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * args.lr * (1.0 + np.cos(np.pi * min(1.0, progress)))

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_val_f1 = -1.0
    best_epoch = -1
    bad_epochs = 0
    history: list[dict[str, Any]] = []
    ckpt_path = outdir / "best_model.pt"
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    t_train0 = time.perf_counter()
    step = 0
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=device, generator=gen)
        ep_loss = 0.0
        for i in range(0, n, args.batch_size):
            idx = perm[i : i + args.batch_size]
            xb = xtr_t[idx]
            ab = auxtr_t[idx]
            yb = ytr_t[idx]
            if args.aug != "none":
                xb = augment_batch(xb, strength=args.aug, generator=gen)
            if noise_bank is not None:
                xb = augment_nstdb_batch(xb, noise_bank, prob=args.noise_aug, generator=gen)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb, ab)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.detach().cpu()) * xb.shape[0]
            step += 1

        # validation
        val_probs = infer_probs(model, xva_t, auxva_t, device=device)
        val_pred = np.argmax(val_probs, axis=1)
        vm = compute_classification_metrics(yva, val_pred)
        val_f1 = float(vm["overall"]["macro_f1"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": ep_loss / n,
                "val_macro_f1": val_f1,
                "val_mcc": float(vm["overall"]["mcc"]),
                "lr": lr_at(step),
            }
        )
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            bad_epochs = 0
            payload = {
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_payload": model_config_payload(args.variant, model),
                "variant": args.variant,
                "epoch": int(epoch),
                "val_macro_f1": float(val_f1),
                "metadata": {
                    "variant": args.variant,
                    "aug": args.aug,
                    "noise_aug": args.noise_aug,
                    "fusion": args.fusion,
                    "loss": args.loss,
                    "label_smoothing": args.label_smoothing,
                    "seed": args.seed,
                    "trainable_parameters": nparams,
                },
            }
            torch.save(payload, ckpt_path)
        else:
            bad_epochs += 1
        if (epoch % 5 == 0) or bad_epochs == 0:
            logger.info(
                "epoch %d/%d loss=%.4f valMF1=%.4f best=%.4f@%d",
                epoch, args.epochs, ep_loss / n, val_f1, best_val_f1, best_epoch,
            )
        if bad_epochs >= args.early_stopping_patience:
            logger.info("early stop at epoch %d (best %d)", epoch, best_epoch)
            break

    train_seconds = time.perf_counter() - t_train0
    logger.info("training done in %.1fs, best val MF1 %.4f @ epoch %d", train_seconds, best_val_f1, best_epoch)

    # reload best checkpoint
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    # tune class multipliers on val via patient-CV
    val_probs = infer_probs(model, xva_t, auxva_t, device=device)
    multipliers, tuned_val_f1, _ = tune_class_multipliers_patient_cv(
        mitdb_parts["val"].y, val_probs, mitdb_parts["val"].subject_ids, n_splits=5
    )
    logger.info("tuned val MF1 %.4f mult=%s", tuned_val_f1, [round(float(m), 3) for m in multipliers])

    # final evaluation cohorts
    results: dict[str, Any] = {
        "variant": args.variant,
        "args": vars(args),
        "trainable_parameters": nparams,
        "best_epoch": int(best_epoch),
        "val_macro_f1_raw": float(best_val_f1),
        "val_macro_f1_tuned": float(tuned_val_f1),
        "class_multipliers": [round(float(m), 6) for m in multipliers],
        "train_seconds": train_seconds,
        "history": history,
    }
    probs_out: dict[str, np.ndarray] = {}

    cohorts: list[tuple[str, Any]] = [("ds2_test", mitdb_parts["test"]), ("incart", incart_part)]
    if args.eval_edb:
        edb_path = Path("data/processed/edb.npz")
        if edb_path.exists():
            edb_part = load_partition(edb_path)
            if args.contract == "streaming":
                edb_part = build_streaming_partition(edb_part)
            cohorts.append(("edb", edb_part))
        else:
            logger.warning("edb.npz missing, skipping EDB eval")

    for tag, part in cohorts:
        ev = evaluate_cohort(model, part, multipliers, device, tag, max_beats=args.max_eval_beats)
        o = ev["metrics_tuned"]["overall"]
        logger.info(
            "%s | Acc=%.4f MF1=%.4f MCC=%.4f | S Se/+= %.3f/%.3f V Se/+= %.3f/%.3f | S FP/h=%.1f",
            tag, o["accuracy"], o["macro_f1"], o["mcc"],
            ev["ec57_tuned"]["S"]["Se"], ev["ec57_tuned"]["S"]["+P"],
            ev["ec57_tuned"]["V"]["Se"], ev["ec57_tuned"]["V"]["+P"],
            ev["alarm_tuned"]["pooled_fp_per_hour"]["S"],
        )
        results[tag] = {k: v for k, v in ev.items() if k not in ("probs", "y_pred_tuned")}
        probs_out[f"{tag}_probs"] = ev["probs"]
        probs_out[f"{tag}_y_true"] = part.y
        probs_out[f"{tag}_y_pred_tuned"] = ev["y_pred_tuned"]
        probs_out[f"{tag}_subject_ids"] = part.subject_ids
        probs_out[f"{tag}_record_ids"] = part.record_ids

    probs_out["val_probs"] = val_probs
    probs_out["val_y_true"] = mitdb_parts["val"].y
    probs_out["val_subject_ids"] = mitdb_parts["val"].subject_ids

    (outdir / "eval_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    np.savez_compressed(outdir / "cohort_probs.npz", **probs_out)
    logger.info("artifacts written to %s", outdir)

    # compact stdout summary line for grid orchestration parsing
    ds2 = results["ds2_test"]["metrics_tuned"]["overall"]
    inc = results["incart"]["metrics_tuned"]["overall"]
    print(
        f"RESULT variant={args.variant} aug={args.aug} fusion={args.fusion} seed={args.seed} "
        f"valMF1tuned={tuned_val_f1:.4f} ds2MF1={ds2['macro_f1']:.4f} ds2MCC={ds2['mcc']:.4f} "
        f"incMF1={inc['macro_f1']:.4f} incMCC={inc['mcc']:.4f} params={nparams}"
    )


if __name__ == "__main__":
    main()
