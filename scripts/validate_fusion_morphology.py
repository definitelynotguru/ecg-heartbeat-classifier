"""P1: Validate synthetic Fusion (F) morphology against real F beats + oversampling/jitter control experiment."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ecg_classifier.config import load_config
from ecg_classifier.data.dataset import BeatPartition, _concat_partitions, load_partition, prepare_datasets
from ecg_classifier.data.fusion_synthesis import synthesize_same_record_fusion
from ecg_classifier.evaluation.bootstrap import paired_patient_bootstrap_diff_ci, patient_bootstrap_ci
from ecg_classifier.evaluation.evaluate import _ec57_summary
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.training.train import train_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("validate_fusion_morphology")


def _cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_n = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b_n = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return a_n @ b_n.T


def audit_synthetic_vs_real_fusion(train_part: BeatPartition, seed: int = 42) -> dict[str, Any]:
    """Compare synthetic F beats against real training F, N, and V beats in waveform & morphology space."""
    aug = synthesize_same_record_fusion(train_part, target_count=2000, seed=seed)
    syn_mask = aug.raw_symbols == "F_syn"
    real_f_mask = (aug.y == 3) & (~syn_mask)
    real_n_mask = aug.y == 0
    real_v_mask = aug.y == 2

    rng = np.random.default_rng(seed)
    x_syn = aug.X[syn_mask]
    x_rf = aug.X[real_f_mask]
    x_rn = aug.X[rng.choice(np.flatnonzero(real_n_mask), size=min(2000, int(real_n_mask.sum())), replace=False)]
    x_rv = aug.X[rng.choice(np.flatnonzero(real_v_mask), size=min(2000, int(real_v_mask.sum())), replace=False)]

    # 1. Mean template cosine similarities
    mean_syn = x_syn.mean(axis=0, keepdims=True)
    mean_rf = x_rf.mean(axis=0, keepdims=True)
    mean_rn = x_rn.mean(axis=0, keepdims=True)
    mean_rv = x_rv.mean(axis=0, keepdims=True)

    # 2. Nearest-neighbor cosine similarity (max cosine sim) from each synthetic F to real F, N, V
    nn_syn_to_rf = _cosine_matrix(x_syn, x_rf).max(axis=1)
    nn_syn_to_rn = _cosine_matrix(x_syn, x_rn).max(axis=1)
    nn_syn_to_rv = _cosine_matrix(x_syn, x_rv).max(axis=1)

    # Nearest-neighbor cosine similarity from each real F to synthetic F (coverage check)
    nn_rf_to_syn = _cosine_matrix(x_rf, x_syn).max(axis=1)
    # Leave-one-out real F -> real F baseline
    rf_sim = _cosine_matrix(x_rf, x_rf)
    np.fill_diagonal(rf_sim, -2.0)
    nn_rf_to_rf = rf_sim.max(axis=1)

    # 3. Template morphology scalar distributions (template_corr, qrs_rms, p_rms)
    def _scalar_stats(mask: np.ndarray) -> dict[str, dict[str, float]]:
        assert aug.template_scalars is not None
        s = aug.template_scalars[mask]
        names = ("template_corr", "qrs_residual_rms", "p_wave_residual_rms")
        return {
            names[i]: {
                "mean": round(float(s[:, i].mean()), 4),
                "std": round(float(s[:, i].std()), 4),
                "median": round(float(np.median(s[:, i])), 4),
            }
            for i in range(3)
        }

    return {
        "counts": {"real_F": int(real_f_mask.sum()), "synthetic_F": int(syn_mask.sum())},
        "mean_template_cosine": {
            "syn_F_vs_real_F": round(float(_cosine_matrix(mean_syn, mean_rf)[0, 0]), 4),
            "syn_F_vs_real_N": round(float(_cosine_matrix(mean_syn, mean_rn)[0, 0]), 4),
            "syn_F_vs_real_V": round(float(_cosine_matrix(mean_syn, mean_rv)[0, 0]), 4),
            "real_F_vs_real_N": round(float(_cosine_matrix(mean_rf, mean_rn)[0, 0]), 4),
            "real_F_vs_real_V": round(float(_cosine_matrix(mean_rf, mean_rv)[0, 0]), 4),
        },
        "nearest_neighbor_cosine": {
            "syn_F_to_nearest_real_F": {"mean": round(float(nn_syn_to_rf.mean()), 4), "median": round(float(np.median(nn_syn_to_rf)), 4)},
            "syn_F_to_nearest_real_N": {"mean": round(float(nn_syn_to_rn.mean()), 4), "median": round(float(np.median(nn_syn_to_rn)), 4)},
            "syn_F_to_nearest_real_V": {"mean": round(float(nn_syn_to_rv.mean()), 4), "median": round(float(np.median(nn_syn_to_rv)), 4)},
            "real_F_to_nearest_syn_F": {"mean": round(float(nn_rf_to_syn.mean()), 4), "median": round(float(np.median(nn_rf_to_syn)), 4)},
            "real_F_to_nearest_real_F_loo": {"mean": round(float(nn_rf_to_rf.mean()), 4), "median": round(float(np.median(nn_rf_to_rf)), 4)},
        },
        "morphology_scalar_distributions": {
            "real_F": _scalar_stats(real_f_mask),
            "synthetic_F": _scalar_stats(syn_mask),
            "real_N": _scalar_stats(real_n_mask),
            "real_V": _scalar_stats(real_v_mask),
        },
    }


def oversample_and_jitter_fusion(train_part: BeatPartition, target_count: int = 2000, seed: int = 42) -> BeatPartition:
    """Control augmentation: simple oversampling of real training F beats + Gaussian noise & amplitude/shift jitter."""
    rng = np.random.default_rng(seed)
    f_idx = np.flatnonzero(train_part.y == 3)
    chosen = rng.choice(f_idx, size=target_count, replace=True)

    x_aug = train_part.X[chosen].copy()
    # Conventional ECG jitter: additive Gaussian noise (sigma=0.05) + random shift (-2..+2) + re-zscore
    noise = rng.normal(0.0, 0.05, size=x_aug.shape).astype(np.float32)
    x_aug = x_aug + noise
    shifts = rng.integers(-2, 3, size=target_count)
    for i, s in enumerate(shifts):
        if s != 0:
            x_aug[i] = np.roll(x_aug[i], int(s))
    x_aug = (x_aug - x_aug.mean(axis=1, keepdims=True)) / (x_aug.std(axis=1, keepdims=True) + 1e-6)

    assert train_part.rr_features is not None
    assert train_part.template_residuals is not None and train_part.template_scalars is not None
    rr_aug = train_part.rr_features[chosen] + rng.normal(0.0, 0.02, size=(target_count, train_part.rr_features.shape[1])).astype(np.float32)
    resid_aug = train_part.template_residuals[chosen] + noise
    scalars_aug = train_part.template_scalars[chosen].copy()

    return BeatPartition(
        X=np.concatenate([train_part.X, x_aug.astype(np.float32)], axis=0),
        y=np.concatenate([train_part.y, np.full(target_count, 3, dtype=np.int64)], axis=0),
        record_ids=np.concatenate([train_part.record_ids, train_part.record_ids[chosen]], axis=0),
        subject_ids=np.concatenate([train_part.subject_ids, train_part.subject_ids[chosen]], axis=0),
        r_peaks=np.concatenate([train_part.r_peaks, train_part.r_peaks[chosen]], axis=0),
        raw_symbols=np.concatenate([train_part.raw_symbols.astype("<U8"), np.full(target_count, "F_ovr", dtype="<U8")], axis=0),
        rr_features=np.concatenate([train_part.rr_features, rr_aug], axis=0),
        template_residuals=np.concatenate([train_part.template_residuals, resid_aug.astype(np.float32)], axis=0),
        template_scalars=np.concatenate([train_part.template_scalars, scalars_aug], axis=0),
    )


def main() -> None:
    cfg = load_config("configs/default.yaml")
    mitdb_parts, _ = prepare_datasets(cfg, force_reprocess=False, download_if_missing=False)
    svdb_part = load_partition(Path("data/processed/svdb.npz"))
    incart_part = load_partition(Path("data/processed/incartdb.npz"))
    base_train = _concat_partitions([mitdb_parts["train"], svdb_part], window_len=cfg.data.window_length)

    logger.info("Running synthetic vs real F morphology distribution & nearest-neighbor audit...")
    morph_audit = audit_synthetic_vs_real_fusion(base_train, seed=42)

    logger.info("Training control model: simple F oversampling + Gaussian/shift jitter (+2,000 beats, seed 42)...")
    ctrl_train = oversample_and_jitter_fusion(base_train, target_count=2000, seed=42)
    ctrl_cfg = replace(cfg, seed=42, training=replace(cfg.training, batch_size=512, max_epochs=18, early_stopping_patience=5))
    ctrl_ckpt = Path("artifacts/checkpoints/wave4_fusion_control_oversample.pt")
    ctrl_hist = Path("artifacts/metrics/wave4_fusion_control_history.json")
    res = train_model(
        config=ctrl_cfg,
        train_part=ctrl_train,
        val_part=mitdb_parts["val"],
        checkpoint_path=ctrl_ckpt,
        history_path=ctrl_hist,
        device_str="cpu",
    )

    ctrl_model = ECGPredictor.from_checkpoint(ctrl_ckpt, device="cpu")
    syn_model = ECGPredictor.from_checkpoint(Path("artifacts/checkpoints/wave4_fusion_cnn1d.pt"), device="cpu")

    control_eval: dict[str, Any] = {"best_epoch": res.best_epoch, "val_macro_f1": round(res.best_val_macro_f1, 4)}
    for split_name, part in (("ds2_strict", mitdb_parts["test"]), ("incart", incart_part)):
        y_ctrl, _ = ctrl_model.predict_batch(
            part.waveform_tensor_array(use_template_channel=True),
            rr_features=part.aux_feature_array(use_template_scalars=True),
        )
        y_syn, _ = syn_model.predict_batch(
            part.waveform_tensor_array(use_template_channel=True),
            rr_features=part.aux_feature_array(use_template_scalars=True),
        )
        m = compute_classification_metrics(part.y, y_ctrl)
        paired = paired_patient_bootstrap_diff_ci(part.y, y_ctrl, y_syn, part.subject_ids, n_bootstrap=1000, seed=42)
        control_eval[split_name] = {
            "overall": m["overall"],
            "ec57_gross": _ec57_summary(m),
            "patient_bootstrap_ci": patient_bootstrap_ci(part.y, y_ctrl, part.subject_ids, n_bootstrap=1000, seed=42),
            "paired_diff_syn_minus_ctrl": paired,
        }
        o, e = m["overall"], _ec57_summary(m)
        pm = paired["overall"]
        print(
            f"CONTROL OVERSAMPLE+JITTER ({split_name}) | Acc={o['accuracy']:.4f} MF1={o['macro_f1']:.4f} MCC={o['mcc']:.4f} "
            f"S={e['S']['Se']*100:4.1f}%/{e['S']['+P']*100:4.1f}% V={e['V']['Se']*100:4.1f}%/{e['V']['+P']*100:4.1f}% "
            f"F={e['F']['Se']*100:4.1f}%/{e['F']['+P']*100:4.1f}% | "
            f"Syn-Ctrl dMF1={pm['macro_f1']['point_diff']:+.4f} [{pm['macro_f1']['ci_low']:+.4f},{pm['macro_f1']['ci_high']:+.4f}]"
        )

    out = {"morphology_audit": morph_audit, "oversample_jitter_control": control_eval}
    out_path = Path("artifacts/metrics/wave4_fusion_morphology_validation.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("MORPHOLOGY AUDIT:", json.dumps(morph_audit, indent=2))


if __name__ == "__main__":
    main()
