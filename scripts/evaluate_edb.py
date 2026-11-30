"""Wave 4.4: Blind external evaluation of Wave 3 & Wave 4 models on European ST-T Database (EDB, 90 records, 79 subjects)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ecg_classifier.data.dataset import BeatPartition
from ecg_classifier.data.external_dbs import prepare_external_database
from ecg_classifier.data.streaming import build_streaming_partition
from ecg_classifier.evaluation.bootstrap import patient_bootstrap_ci
from ecg_classifier.evaluation.evaluate import _ec57_summary, compute_ec57_record_average
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.models.sequence_tcn import load_sequence_checkpoint, predict_mean_ensemble
from ecg_classifier.training.checkpoints import load_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("evaluate_edb")


def _summarize(y_true: np.ndarray, y_pred: np.ndarray, part: BeatPartition, seed: int = 42) -> dict[str, Any]:
    m = compute_classification_metrics(y_true, y_pred)
    return {
        "overall": m["overall"],
        "ec57_gross": _ec57_summary(m),
        "ec57_record_average": compute_ec57_record_average(y_true, y_pred, part.record_ids),
        "patient_bootstrap_ci": patient_bootstrap_ci(y_true, y_pred, part.subject_ids, n_bootstrap=1000, seed=seed),
    }


def main() -> None:
    edb_part, edb_audit = prepare_external_database(
        db_name="edb",
        raw_dir="data/raw/edb",
        processed_path="data/processed/edb.npz",
        metadata_path="data/metadata/edb_audit.json",
        target_fs=360,
        force_reprocess=False,
    )
    logger.info(
        "EDB ready: %d beats across %d records and %d unique subjects",
        len(edb_part.y),
        len(set(edb_part.record_ids.tolist())),
        len(set(edb_part.subject_ids.tolist())),
    )

    # 1-3: Wave 3.1 CNN, Wave 3.2 TCN, Wave 4.1 Mean Ensemble (raw argmax)
    encoder, _ = load_checkpoint(Path("artifacts/checkpoints/cross_db_cnn1d.pt"), device="cpu")
    tcn, _ = load_sequence_checkpoint(Path("artifacts/checkpoints/cross_db_seq_tcn.pt"), device="cpu")
    ens_pred, _, cnn_probs, tcn_probs = predict_mean_ensemble(encoder, tcn, edb_part, tcn_weight=0.5, device="cpu")
    cnn_pred = np.argmax(cnn_probs, axis=1).astype(np.int64)
    tcn_pred = np.argmax(tcn_probs, axis=1).astype(np.int64)

    # 4: Wave 4.2 Fusion CNN (Seed 42)
    fusion_pred_model = ECGPredictor.from_checkpoint(Path("artifacts/checkpoints/wave4_fusion_cnn1d.pt"), device="cpu")
    fusion_pred, _ = fusion_pred_model.predict_batch(
        edb_part.waveform_tensor_array(use_template_channel=True),
        rr_features=edb_part.aux_feature_array(use_template_scalars=True),
    )

    # 5: Wave 4.3 Streaming CNN (50 ms post-R, no post-RR)
    edb_stream = build_streaming_partition(edb_part)
    stream_pred_model = ECGPredictor.from_checkpoint(Path("artifacts/checkpoints/wave4_streaming_cnn1d.pt"), device="cpu")
    stream_pred, _ = stream_pred_model.predict_batch(
        edb_stream.waveform_tensor_array(use_template_channel=True),
        rr_features=edb_stream.aux_feature_array(use_template_scalars=True),
    )

    models = {
        "cnn_3_1_raw": _summarize(edb_part.y, cnn_pred, edb_part),
        "tcn_3_2_raw": _summarize(edb_part.y, tcn_pred, edb_part),
        "mean_ensemble_raw": _summarize(edb_part.y, ens_pred, edb_part),
        "fusion_4_2_raw": _summarize(edb_part.y, fusion_pred, edb_part),
        "streaming_4_3_raw": _summarize(edb_stream.y, stream_pred, edb_stream),
    }

    report = {
        "database": "edb",
        "num_records": len(set(edb_part.record_ids.tolist())),
        "num_subjects": len(set(edb_part.subject_ids.tolist())),
        "num_beats": int(len(edb_part.y)),
        "class_counts": edb_audit["summary"]["class_counts"],
        "models": models,
    }
    out_path = Path("artifacts/metrics/wave4_edb_evaluation.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== BLIND EXTERNAL EDB ({report['num_records']} records, {report['num_subjects']} subjects, {report['num_beats']:,} beats) ===")
    for name, res in models.items():
        o = res["overall"]
        e = res["ec57_gross"]
        ci = res["patient_bootstrap_ci"]["overall"]
        print(
            f"  {name:18s} | Acc={o['accuracy']:.4f} MF1={o['macro_f1']:.4f} [{ci['macro_f1']['ci_low']:.3f},{ci['macro_f1']['ci_high']:.3f}] "
            f"MCC={o['mcc']:.4f} [{ci['mcc']['ci_low']:.3f},{ci['mcc']['ci_high']:.3f}] | "
            f"S={e['S']['Se']*100:4.1f}%/{e['S']['+P']*100:4.1f}% "
            f"V={e['V']['Se']*100:4.1f}%/{e['V']['+P']*100:4.1f}% "
            f"F={e['F']['Se']*100:4.1f}%/{e['F']['+P']*100:4.1f}%"
        )


if __name__ == "__main__":
    main()
