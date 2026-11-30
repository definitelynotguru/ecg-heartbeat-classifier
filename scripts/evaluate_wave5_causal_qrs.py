"""Wave 5.3: End-to-end strictly causal QRS detector + Streaming CNN evaluation on raw WFDB recordings.

Pipeline per raw recording (ZERO future samples read after t_decision):
  raw WFDB -> causal linear resample (if != 360 Hz) -> causal_qrs.detect_qrs_causal()
  -> causal 0.5-40 Hz sosfilt -> 108-sample window [r_peak - 90, r_peak + 18] -> causal RR/template
  -> Wave 4.3 Causal Streaming CNN (9,454 params, 1 CPU thread)

Evaluates:
  - QRS detector Recall & Precision within EC57 ±150 ms tolerance
  - Median and p95 algorithmic sample-to-decision delay (ms) + single-beat CNN CPU latency (ms)
  - End-to-end classification on matched beats + S FP/h (explicitly separated from reference-peak streaming)
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import wfdb

from ecg_classifier.config import load_config
from ecg_classifier.data.annotations import map_symbol_to_aami

AAMI_CLASS_TO_INDEX = {"N": 0, "S": 1, "V": 2, "F": 3}
from ecg_classifier.data.causal_qrs import detect_qrs_causal, match_detected_to_reference
from ecg_classifier.data.external_dbs import (
    _extract_patient_id,
    _select_external_channel,
)
from ecg_classifier.data.splits import SHARED_SUBJECT_MAP, get_split_definition
from ecg_classifier.data.streaming import (
    STREAMING_POST_SAMPLES,
    STREAMING_PRE_SAMPLES,
    causal_resample_linear,
    extract_causal_streaming_record,
)
from ecg_classifier.evaluation.alarm_metrics import compute_alarm_rates
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.inference.predict import ECGPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("evaluate_wave5_causal_qrs")


def _eval_raw_db(
    name: str,
    raw_dir: Path,
    record_ids: list[str],
    db_name: str,
    predictor: ECGPredictor,
    subject_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    total_tp = 0
    total_fp = 0
    total_fn = 0
    all_delays: list[np.ndarray] = []

    matched_y_true: list[np.ndarray] = []
    matched_y_pred: list[np.ndarray] = []
    matched_r_peaks: list[np.ndarray] = []
    matched_rec_ids: list[np.ndarray] = []
    total_hours = 0.0
    total_spurious_s = 0
    joint_tp = [0, 0, 0, 0]
    joint_fp = [0, 0, 0, 0]
    joint_fn = [0, 0, 0, 0]
    resample_buffers_ms: list[float] = []

    for rec_id in record_ids:
        rec_path = str(raw_dir / rec_id)
        record = wfdb.rdrecord(rec_path)
        ann = wfdb.rdann(rec_path, "atr")
        orig_fs = int(round(float(record.fs)))
        ch_idx, _ = _select_external_channel(record.sig_name, db_name)
        raw_sig = np.asarray(record.p_signal[:, ch_idx], dtype=np.float64)
        raw_sig = np.nan_to_num(raw_sig, nan=0.0, posinf=0.0, neginf=0.0)

        # Keep only reference AAMI beats for fair EC57 QRS matching
        ref_samples_raw = []
        ref_labels = []
        for s, sym in zip(ann.sample, ann.symbol):
            cls_name = map_symbol_to_aami(str(sym))
            if cls_name is not None and cls_name in AAMI_CLASS_TO_INDEX:
                ref_samples_raw.append(int(s))
                ref_labels.append(int(AAMI_CLASS_TO_INDEX[cls_name]))
        ref_samples_arr = np.asarray(ref_samples_raw, dtype=np.int64)
        ref_labels_arr = np.asarray(ref_labels, dtype=np.int64)

        if orig_fs != 360:
            sig_360, ref_peaks_360 = causal_resample_linear(raw_sig, ref_samples_arr, orig_fs=orig_fs, target_fs=360)
            resample_buffers_ms.append(1000.0 / float(orig_fs))
        else:
            sig_360 = raw_sig
            ref_peaks_360 = ref_samples_arr
            resample_buffers_ms.append(0.0)

        if len(ref_peaks_360) > 1:
            total_hours += float(ref_peaks_360.max() - ref_peaks_360.min()) / (360.0 * 3600.0)

        qrs = detect_qrs_causal(sig_360, fs=360, post_samples=STREAMING_POST_SAMPLES)
        m_det, m_ref, tp, fp, fn = match_detected_to_reference(qrs.r_peaks, ref_peaks_360, tolerance_samples=54)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        if len(qrs.delay_ms) > 0:
            all_delays.append(qrs.delay_ms)

        if len(qrs.r_peaks) == 0:
            continue

        # Extract strictly causal streaming features on ALL detected peaks (zero ground-truth peak knowledge!)
        subj = subject_map.get(rec_id, rec_id) if subject_map else _extract_patient_id(db_name, rec_id, record.comments)
        det_syms = ["N"] * len(qrs.r_peaks)
        part_det = extract_causal_streaming_record(
            raw_signal=sig_360,
            annotation_samples=qrs.r_peaks,
            annotation_symbols=det_syms,
            record_id=rec_id,
            subject_id=subj,
            orig_fs=360,
            target_fs=360,
            pre_samples=STREAMING_PRE_SAMPLES,
            post_samples=STREAMING_POST_SAMPLES,
        )
        if len(part_det.y) == 0:
            continue

        det_preds, _ = predictor.predict_batch(
            part_det.waveform_tensor_array(use_template_channel=True),
            rr_features=part_det.aux_feature_array(use_template_scalars=True),
        )
        # Map extracted part_det.r_peaks back to qrs.r_peaks indices
        peak_to_pred = {int(rp): int(pr) for rp, pr in zip(part_det.r_peaks, det_preds)}

        matched_det_set = set(m_det.tolist())
        matched_ref_set = set(m_ref.tolist())
        for d_idx, rp in enumerate(qrs.r_peaks):
            if d_idx not in matched_det_set:
                sp_cls = peak_to_pred.get(int(rp), 0)
                joint_fp[sp_cls] += 1
                if sp_cls == 1:
                    total_spurious_s += 1
        for r_idx, r_cls in enumerate(ref_labels_arr):
            if r_idx not in matched_ref_set:
                joint_fn[int(r_cls)] += 1

        rec_yt: list[int] = []
        rec_yp: list[int] = []
        rec_rp: list[int] = []
        for d_i, r_i in zip(m_det, m_ref):
            rp_val = int(qrs.r_peaks[d_i])
            if rp_val in peak_to_pred:
                yt_c = int(ref_labels_arr[r_i])
                yp_c = peak_to_pred[rp_val]
                rec_yt.append(yt_c)
                rec_yp.append(yp_c)
                rec_rp.append(rp_val)
                if yt_c == yp_c:
                    joint_tp[yt_c] += 1
                else:
                    joint_fn[yt_c] += 1
                    joint_fp[yp_c] += 1
        if rec_yt:
            matched_y_true.append(np.asarray(rec_yt, dtype=np.int64))
            matched_y_pred.append(np.asarray(rec_yp, dtype=np.int64))
            matched_r_peaks.append(np.asarray(rec_rp, dtype=np.int64))
            matched_rec_ids.append(np.asarray([rec_id] * len(rec_yt)))

    det_recall = total_tp / max(total_tp + total_fn, 1)
    det_precision = total_tp / max(total_tp + total_fp, 1)
    delays = np.concatenate(all_delays) if all_delays else np.array([0.0])
    resample_buffer_ms = float(max(resample_buffers_ms)) if resample_buffers_ms else 0.0

    y_t = np.concatenate(matched_y_true)
    y_p = np.concatenate(matched_y_pred)
    rp_all = np.concatenate(matched_r_peaks)
    rec_all = np.concatenate(matched_rec_ids)
    cls_metrics = compute_classification_metrics(y_t, y_p)
    alarms = compute_alarm_rates(y_t, y_p, rp_all, rec_all, fs=360.0)
    matched_s_fp = int(np.sum((y_p == 1) & (y_t != 1)))
    total_s_fph_incl_spurious = float((matched_s_fp + total_spurious_s) / max(total_hours, 1e-6))

    # Joint event-level detection + classification metrics (missed ref = FN, spurious det = FP)
    cls_names = ("N", "S", "V", "F")
    joint_per_class = {}
    joint_f1s = []
    for c_idx, cname in enumerate(cls_names):
        tp_c, fp_c, fn_c = int(joint_tp[c_idx]), int(joint_fp[c_idx]), int(joint_fn[c_idx])
        se_c = tp_c / max(tp_c + fn_c, 1)
        pp_c = tp_c / max(tp_c + fp_c, 1)
        f1_c = (2 * tp_c) / max(2 * tp_c + fp_c + fn_c, 1)
        joint_per_class[cname] = {"tp": tp_c, "fp": fp_c, "fn": fn_c, "recall": float(se_c), "precision": float(pp_c), "f1": float(f1_c)}
        joint_f1s.append(f1_c)
    joint_macro_f1 = float(np.mean(joint_f1s))

    # Measure single-beat CPU latency at threads=1
    x1 = np.zeros((1, 2, 108), dtype=np.float32)
    a1 = np.zeros((1, 7), dtype=np.float32)
    for _ in range(10):
        predictor.predict_batch(x1, rr_features=a1)
    t0 = time.perf_counter()
    for _ in range(200):
        predictor.predict_batch(x1, rr_features=a1)
    infer_ms = (time.perf_counter() - t0) / 200.0 * 1000.0

    summary = {
        "num_records": len(record_ids),
        "detector": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "recall": float(det_recall),
            "precision": float(det_precision),
            "median_delay_ms": float(np.median(delays)),
            "p95_delay_ms": float(np.percentile(delays, 95)),
            "resample_buffer_ms": resample_buffer_ms,
            "single_beat_cnn_ms": float(infer_ms),
            "total_p95_sample_to_decision_ms": float(np.percentile(delays, 95) + resample_buffer_ms + infer_ms),
        },
        "matched_classification": {
            "matched_beats": int(len(y_t)),
            "overall": cls_metrics["overall"],
            "per_class": cls_metrics["per_class"],
            "matched_s_fp_per_hour": alarms["pooled_fp_per_hour"]["S"],
            "spurious_s_alarms": total_spurious_s,
            "total_s_fp_per_hour_incl_spurious": total_s_fph_incl_spurious,
        },
        "joint_event_level": {
            "macro_f1": joint_macro_f1,
            "per_class": joint_per_class,
        },
    }
    print(
        f"CAUSAL QRS END-TO-END ({name:10s}) | QRS R={det_recall*100:.2f}% P={det_precision*100:.2f}% | "
        f"p95={np.percentile(delays, 95):.1f}ms +{resample_buffer_ms:.2f}ms resamp +{infer_ms:.3f}ms CNN = {summary['detector']['total_p95_sample_to_decision_ms']:.1f}ms | "
        f"Matched MF1={cls_metrics['overall']['macro_f1']:.4f} MCC={cls_metrics['overall']['mcc']:.4f} | "
        f"Joint Event MF1={joint_macro_f1:.4f} (S={joint_per_class['S']['recall']*100:.1f}%/{joint_per_class['S']['precision']*100:.1f}%, V={joint_per_class['V']['recall']*100:.1f}%/{joint_per_class['V']['precision']*100:.1f}%) | "
        f"S_FP/h={total_s_fph_incl_spurious:.1f}"
    )
    return summary


def main() -> None:
    torch.set_num_threads(1)
    cfg = load_config("configs/default.yaml")
    split = get_split_definition(cfg.data.split_mode)
    predictor = ECGPredictor.from_checkpoint(Path("artifacts/checkpoints/wave4_streaming_cnn1d.pt"), device="cpu")

    incart_dir = Path("data/raw/incartdb")
    incart_recs = sorted({p.stem for p in incart_dir.glob("*.hea")})

    payload = {
        "ds2_strict": _eval_raw_db("DS2_strict", Path(cfg.paths.raw_dir), list(split.test_records), "mitdb", predictor, SHARED_SUBJECT_MAP),
        "incart": _eval_raw_db("INCART", incart_dir, incart_recs, "incartdb", predictor, None),
    }
    out_path = Path("artifacts/metrics/wave5_causal_qrs_end_to_end.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
