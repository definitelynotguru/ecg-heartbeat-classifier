"""Build a compact (~150 KB) curated real-patient demo bundle from held-out MIT-BIH DS2_strict.

Outputs assets/demo_bundle.npz so the Streamlit dashboard loads in <50 ms with real
held-out beats (N, LBBB, S, V, F) and three 10-second raw 360 Hz ECG strips for live
causal Pan-Tompkins QRS detection.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import wfdb

from ecg_classifier.config import load_config
from ecg_classifier.data.annotations import map_symbol_to_aami
from ecg_classifier.data.dataset import prepare_datasets

OUT_PATH = Path("assets/demo_bundle.npz")
AAMI_TO_IDX = {"N": 0, "S": 1, "V": 2, "F": 3}


def _pick_beat(part, *, target_y: int, preferred_record: str | None = None, min_idx: int = 40) -> int:
    idxs = np.where(part.y == target_y)[0]
    if preferred_record is not None:
        rec_idxs = [int(i) for i in idxs if str(part.record_ids[i]) == preferred_record and i >= min_idx]
        if rec_idxs:
            return rec_idxs[len(rec_idxs) // 3]
    valid = [int(i) for i in idxs if i >= min_idx]
    return valid[len(valid) // 3] if valid else int(idxs[0])


def main() -> None:
    cfg = load_config("configs/default.yaml")
    ds, _ = prepare_datasets(cfg)
    test = ds["test"]

    curated_specs = [
        ("Normal Sinus (N)", "Clean sinus beat on unseen patient", 0, "100"),
        ("LBBB Bundle-Branch (N)", "Wide QRS (Rec 111) rescued by causal template residual", 0, "111"),
        ("Atrial Premature (S)", "Early upper-chamber beat with shortened pre-RR ratio", 1, "209"),
        ("Supraventricular Run (S)", "Sustained atrial ectopy from held-out Rec 232", 1, "232"),
        ("Ventricular PVC (V)", "Wide abnormal lower-chamber beat with high residual", 2, "200"),
        ("PVC Bigeminy (V)", "Alternating premature ventricular beat (Rec 228)", 2, "228"),
        ("True Fusion Beat (F)", "Normal + ventricular co-firing beat (Rec 213)", 3, "213"),
        ("RBBB Normal (N)", "Right bundle-branch morphology (Rec 212)", 0, "212"),
    ]

    sample_X = []
    sample_aux = []
    sample_y = []
    sample_titles = []
    sample_notes = []
    sample_records = []
    sample_rpeaks = []

    wf_all = test.waveform_tensor_array(use_template_channel=True)
    aux_all = test.aux_feature_array(use_template_scalars=True)
    for title, note, target_y, pref_rec in curated_specs:
        idx = _pick_beat(test, target_y=target_y, preferred_record=pref_rec)
        sample_X.append(wf_all[idx].astype(np.float32))
        sample_aux.append(aux_all[idx].astype(np.float32))
        sample_y.append(int(test.y[idx]))
        sample_titles.append(title)
        sample_notes.append(note)
        sample_records.append(str(test.record_ids[idx]))
        sample_rpeaks.append(int(test.r_peaks[idx]))

    # Extract 3 real 10-second raw 360 Hz strips from held-out DS2_strict records
    raw_dir = Path(cfg.paths.raw_dir)
    strip_specs = [
        ("Rec 200 · Frequent PVCs (10 s)", "200", 360 * 60),
        ("Rec 228 · PVC Bigeminy (10 s)", "228", 360 * 120),
        ("Rec 233 · Mixed V + N Rhythm (10 s)", "233", 360 * 90),
    ]
    strip_len = 360 * 10
    strip_signals = []
    strip_titles = []
    strip_records = []
    strip_ref_peaks = []
    strip_ref_labels = []

    for title, rec_id, start in strip_specs:
        rec = wfdb.rdrecord(str(raw_dir / rec_id))
        ann = wfdb.rdann(str(raw_dir / rec_id), "atr")
        ch = rec.sig_name.index("MLII") if "MLII" in rec.sig_name else 0
        sig = rec.p_signal[start : start + strip_len, ch].astype(np.float32)
        peaks = []
        labels = []
        for s, sym in zip(ann.sample, ann.symbol):
            if start <= int(s) < start + strip_len:
                cls = map_symbol_to_aami(str(sym))
                if cls is not None and cls in AAMI_TO_IDX:
                    peaks.append(int(s) - start)
                    labels.append(int(AAMI_TO_IDX[cls]))
        strip_signals.append(sig)
        strip_titles.append(title)
        strip_records.append(rec_id)
        strip_ref_peaks.append(np.asarray(peaks, dtype=np.int32))
        strip_ref_labels.append(np.asarray(labels, dtype=np.int32))

    # 5-minute two-lead raw strip (Rec 200) for the C++ streaming-engine demo:
    # stored as int16 milli-mV x1000 (0.001 mV resolution, far below noise floor).
    stream_rec_id = "200"
    stream_len = 360 * 300
    rec = wfdb.rdrecord(str(raw_dir / stream_rec_id))
    ann = wfdb.rdann(str(raw_dir / stream_rec_id), "atr")
    sig2 = rec.p_signal[:stream_len, :2].astype(np.float64)
    sig2 = np.nan_to_num(sig2)
    stream_i16 = np.clip(np.round(sig2 * 1000.0), -32768, 32767).astype(np.int16)
    speaks = []
    slabels = []
    for smp, sym in zip(ann.sample, ann.symbol):
        if int(smp) < stream_len:
            cls = map_symbol_to_aami(str(sym))
            if cls is not None and cls in AAMI_TO_IDX:
                speaks.append(int(smp))
                slabels.append(int(AAMI_TO_IDX[cls]))
    stream_leads = np.asarray(rec.sig_name[:2])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_PATH,
        stream_signal_i16=stream_i16,
        stream_ref_peaks=np.asarray(speaks, dtype=np.int32),
        stream_ref_labels=np.asarray(slabels, dtype=np.int32),
        stream_lead_names=stream_leads,
        stream_record=np.asarray(stream_rec_id),
        sample_X=np.stack(sample_X, axis=0),
        sample_aux=np.stack(sample_aux, axis=0),
        sample_y=np.asarray(sample_y, dtype=np.int64),
        sample_titles=np.asarray(sample_titles),
        sample_notes=np.asarray(sample_notes),
        sample_records=np.asarray(sample_records),
        sample_rpeaks=np.asarray(sample_rpeaks, dtype=np.int64),
        strip_signals=np.stack(strip_signals, axis=0),
        strip_titles=np.asarray(strip_titles),
        strip_records=np.asarray(strip_records),
        strip_ref_peaks=np.array(strip_ref_peaks, dtype=object),
        strip_ref_labels=np.array(strip_ref_labels, dtype=object),
    )
    size_kb = OUT_PATH.stat().st_size / 1024.0
    print(f"Saved {OUT_PATH} ({size_kb:.1f} KB) | {len(sample_y)} curated beats + {len(strip_signals)} 10s strips")


if __name__ == "__main__":
    main()
