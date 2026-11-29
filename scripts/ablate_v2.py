"""Validation-only ablation comparing loss strategies with 6 causal RR features."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch

from ecg_classifier.config import load_config
from ecg_classifier.data.dataset import prepare_datasets
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.evaluation.thresholds import tune_class_multipliers
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.training.train import train_model


def run_one(strategy: str) -> dict[str, object]:
    torch.set_num_threads(1)
    cfg = load_config("configs/default.yaml")
    cfg = replace(
        cfg,
        training=replace(cfg.training, imbalance_strategy=strategy, max_epochs=25, early_stopping_patience=6),
    )
    parts, _ = prepare_datasets(cfg, force_reprocess=False, download_if_missing=False)
    ckpt = Path(f"artifacts/ablations_v2/rr_{strategy}.pt")
    res = train_model(cfg, parts["train"], parts["val"], checkpoint_path=ckpt, device_str="cpu")
    pred = ECGPredictor.from_checkpoint(ckpt, device="cpu")
    _, val_probs = pred.predict_batch(parts["val"].X, rr_features=parts["val"].rr_features)
    raw_preds = val_probs.argmax(axis=1)
    raw_m = compute_classification_metrics(parts["val"].y, raw_preds)
    mult, _ = tune_class_multipliers(parts["val"].y, val_probs)
    tuned_preds = (val_probs * mult[None, :]).argmax(axis=1)
    tuned_m = compute_classification_metrics(parts["val"].y, tuned_preds)
    return {
        "name": f"rr_{strategy}",
        "strategy": strategy,
        "best_epoch": res.best_epoch,
        "val_macro_f1_raw": round(raw_m["overall"]["macro_f1"], 4),
        "val_macro_f1_tuned": round(tuned_m["overall"]["macro_f1"], 4),
        "val_bal_acc_tuned": round(tuned_m["overall"]["balanced_accuracy"], 4),
        "val_mcc_tuned": round(tuned_m["overall"]["mcc"], 4),
        "val_s_recall_raw": round(raw_m["per_class"]["S"]["recall"], 4),
        "val_s_recall_tuned": round(tuned_m["per_class"]["S"]["recall"], 4),
        "val_f1_per_class_tuned": {k: round(tuned_m["per_class"][k]["f1"], 4) for k in ("N", "S", "V", "F")},
        "multipliers": [round(float(v), 3) for v in mult],
        "train_sec": round(res.total_train_seconds, 1),
    }


def main() -> None:
    strategies = ["sqrt_inverse", "inverse", "focal_sqrt_inverse"]
    with ProcessPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(run_one, strategies))
    out = Path("artifacts/metrics/validation_ablations_v2_rr.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for r in results:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
