"""Wave 4.2: Train and empirically evaluate Cross-DB CNN with same-record N/V Fusion synthesis (3 seeds)."""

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
from ecg_classifier.evaluation.bootstrap import patient_bootstrap_ci
from ecg_classifier.evaluation.evaluate import _ec57_summary, compute_ec57_record_average
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.training.train import train_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("train_wave4_fusion")


def _eval_raw(predictor: ECGPredictor, part: BeatPartition, seed: int) -> dict[str, Any]:
    use_template = predictor.model.in_channels == 2
    y_pred, _ = predictor.predict_batch(
        part.waveform_tensor_array(use_template_channel=use_template),
        rr_features=part.aux_feature_array(use_template_scalars=use_template),
    )
    m = compute_classification_metrics(part.y, y_pred)
    return {
        "overall": m["overall"],
        "ec57_gross": _ec57_summary(m),
        "ec57_record_average": compute_ec57_record_average(part.y, y_pred, part.record_ids),
        "patient_bootstrap_ci": patient_bootstrap_ci(part.y, y_pred, part.subject_ids, n_bootstrap=1000, seed=seed),
    }


def main() -> None:
    cfg = load_config("configs/default.yaml")
    mitdb_parts, _ = prepare_datasets(cfg, force_reprocess=False, download_if_missing=False)
    svdb_part = load_partition(Path("data/processed/svdb.npz"))
    incart_part = load_partition(Path("data/processed/incartdb.npz"))

    base_train = _concat_partitions([mitdb_parts["train"], svdb_part], window_len=cfg.data.window_length)
    seeds = [42, 43, 44]
    seed_results: dict[str, Any] = {}

    for seed in seeds:
        aug_train = synthesize_same_record_fusion(base_train, target_count=2000, seed=seed)
        run_cfg = replace(
            cfg,
            seed=seed,
            training=replace(cfg.training, batch_size=512, max_epochs=18, early_stopping_patience=5),
        )
        ckpt_path = Path(f"artifacts/checkpoints/wave4_fusion_cnn1d_s{seed}.pt")
        hist_path = Path(f"artifacts/metrics/wave4_fusion_history_s{seed}.json")
        res = train_model(
            config=run_cfg,
            train_part=aug_train,
            val_part=mitdb_parts["val"],
            checkpoint_path=ckpt_path,
            history_path=hist_path,
            device_str="cpu",
        )
        predictor = ECGPredictor.from_checkpoint(ckpt_path, device="cpu")
        ds2 = _eval_raw(predictor, mitdb_parts["test"], seed=seed)
        incart = _eval_raw(predictor, incart_part, seed=seed)
        seed_results[str(seed)] = {
            "best_epoch": res.best_epoch,
            "val_macro_f1": round(res.best_val_macro_f1, 4),
            "ds2_strict": ds2,
            "incart": incart,
        }
        d_o, d_e = ds2["overall"], ds2["ec57_gross"]
        i_o, i_e = incart["overall"], incart["ec57_gross"]
        print(
            f"SEED {seed} | DS2: Acc={d_o['accuracy']:.4f} MF1={d_o['macro_f1']:.4f} MCC={d_o['mcc']:.4f} "
            f"S={d_e['S']['Se']*100:4.1f}%/{d_e['S']['+P']*100:4.1f}% "
            f"V={d_e['V']['Se']*100:4.1f}%/{d_e['V']['+P']*100:4.1f}% "
            f"F={d_e['F']['Se']*100:4.1f}%/{d_e['F']['+P']*100:4.1f}%"
        )
        print(
            f"SEED {seed} | INC: Acc={i_o['accuracy']:.4f} MF1={i_o['macro_f1']:.4f} MCC={i_o['mcc']:.4f} "
            f"S={i_e['S']['Se']*100:4.1f}%/{i_e['S']['+P']*100:4.1f}% "
            f"V={i_e['V']['Se']*100:4.1f}%/{i_e['V']['+P']*100:4.1f}% "
            f"F={i_e['F']['Se']*100:4.1f}%/{i_e['F']['+P']*100:4.1f}%"
        )

    # Copy seed 42 checkpoint as canonical wave4_fusion_cnn1d.pt for downstream evaluation
    canonical = Path("artifacts/checkpoints/wave4_fusion_cnn1d.pt")
    canonical.write_bytes(Path("artifacts/checkpoints/wave4_fusion_cnn1d_s42.pt").read_bytes())

    report = {
        "synthetic_fusion_target_count": 2000,
        "seeds": seeds,
        "results": seed_results,
    }
    out_path = Path("artifacts/metrics/wave4_fusion_evaluation.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
