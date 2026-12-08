"""Wave 7 quick-win evaluations from existing GPU-campaign probability artifacts.

Computes, per cohort (DS2_strict / INCART / EDB), for both SphygmosNet offline finals
(3 seeds) and the 9.5k control:

  1. Calibration: expected calibration error (ECE), Brier score, max-prob accuracy curve
  2. Worst-patient minimax: per-patient macro F1 distribution + worst-5 patients
  3. Seed ensembling: prob-averaged ensemble-of-3 vs best single seed (free variance reduction)

Writes artifacts/metrics/wave7_quick_evals.json and prints a compact score table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ecg_classifier.evaluation.metrics import compute_classification_metrics  # noqa: E402

CLASS_NAMES = ["N", "S", "V", "F"]


def load_probs(artifacts: Path, run_name: str) -> dict[str, np.ndarray]:
    path = artifacts / run_name / "cohort_probs.npz"
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.keys()}


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """ECE over predicted-class confidence vs correctness, uniform-mass bins."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(np.float64)
    order = np.argsort(conf)
    conf_s, correct_s = conf[order], correct[order]
    n = len(conf)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = int(b * n / n_bins), int((b + 1) * n / n_bins)
        if hi <= lo:
            continue
        acc_b = correct_s[lo:hi].mean()
        conf_b = conf_s[lo:hi].mean()
        ece += (hi - lo) / n * abs(acc_b - conf_b)
    return float(ece)


def brier_score_multiclass(probs: np.ndarray, y_true: np.ndarray) -> float:
    n_classes = probs.shape[1]
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def confidence_stratified_accuracy(probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Accuracy at coverage levels — the abstention curve in 4 points."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(np.float64)
    order = np.argsort(-conf)
    out = {}
    for cov in (1.0, 0.9, 0.8, 0.5):
        k = max(int(cov * len(order)), 1)
        out[f"acc_at_{int(cov*100)}pct_coverage"] = float(correct[order[:k]].mean())
    return out


def per_patient_metrics(y_true: np.ndarray, y_pred: np.ndarray, subject_ids: np.ndarray, record_ids: np.ndarray) -> list[dict]:
    rows = []
    for subj in sorted(set(subject_ids.tolist())):
        mask = subject_ids == subj
        if mask.sum() < 30:
            continue
        m = compute_classification_metrics(y_true[mask], y_pred[mask])["overall"]
        recs = sorted(set(record_ids[mask].tolist()))
        rows.append({
            "subject": str(subj),
            "records": recs,
            "n_beats": int(mask.sum()),
            "macro_f1": float(m["macro_f1"]),
            "mcc": float(m["mcc"]),
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="/Users/devin/sphygmos_artifacts/extracted/sphygmos")
    ap.add_argument("--out", default="artifacts/metrics/wave7_quick_evals.json")
    args = ap.parse_args()
    artifacts = Path(args.artifacts)

    sph_runs = [
        "canonical__offline__aug-strong__fus1__sqrt_inverse__ls0.05__ep70__s42",
        "canonical__offline__aug-strong__fus1__sqrt_inverse__ls0.05__ep70__s43",
        "canonical__offline__aug-strong__fus1__sqrt_inverse__ls0.05__ep70__s44",
    ]
    ctrl_runs = ["control_cnn__offline__aug-light__fus1__sqrt_inverse__ls0.05__ep40__s42"]

    sph = [load_probs(artifacts, r) for r in sph_runs]
    ctrl = [load_probs(artifacts, r) for r in ctrl_runs]

    out: dict = {"cohorts": {}}
    for cohort, label in (("ds2_test", "DS2_strict"), ("incart", "INCART"), ("edb", "EDB")):
        if f"{cohort}_probs" not in sph[0]:
            continue
        y_true = sph[0][f"{cohort}_y_true"].astype(np.int64)
        subj = sph[0][f"{cohort}_subject_ids"]
        recs = sph[0][f"{cohort}_record_ids"]

        # seed-mean ensemble probs (raw argmax comparison)
        ens_probs = sum(d[f"{cohort}_probs"].astype(np.float64) for d in sph) / len(sph)
        s42_probs = sph[0][f"{cohort}_probs"].astype(np.float64)
        ens_pred = ens_probs.argmax(axis=1).astype(np.int64)
        s42_pred = s42_probs.argmax(axis=1).astype(np.int64)

        row: dict = {}
        for tag, probs, pred in (("ensemble3", ens_probs, ens_pred), ("single_seed42", s42_probs, s42_pred)):
            m = compute_classification_metrics(y_true, pred)["overall"]
            row[tag] = {
                "macro_f1": float(m["macro_f1"]),
                "mcc": float(m["mcc"]),
                "accuracy": float(m["accuracy"]),
                "ece": expected_calibration_error(probs, y_true),
                "brier": brier_score_multiclass(probs, y_true),
                **confidence_stratified_accuracy(probs, y_true),
            }

        # control arm
        if ctrl and f"{cohort}_probs" in ctrl[0]:
            cp = ctrl[0][f"{cohort}_probs"].astype(np.float64)
            cpred = cp.argmax(axis=1).astype(np.int64)
            cm = compute_classification_metrics(ctrl[0][f"{cohort}_y_true"].astype(np.int64), cpred)["overall"]
            row["control"] = {
                "macro_f1": float(cm["macro_f1"]),
                "mcc": float(cm["mcc"]),
                "ece": expected_calibration_error(cp, ctrl[0][f"{cohort}_y_true"].astype(np.int64)),
                "brier": brier_score_multiclass(cp, ctrl[0][f"{cohort}_y_true"].astype(np.int64)),
            }

        # per-patient distribution (ensemble)
        patients = per_patient_metrics(y_true, ens_pred, subj, recs)
        patients.sort(key=lambda r: r["macro_f1"])
        row["worst_patients"] = patients[:5]
        row["patient_mf1_median"] = float(np.median([p["macro_f1"] for p in patients]))
        row["patient_mf1_worst"] = float(patients[0]["macro_f1"]) if patients else 0.0
        row["patient_mf1_p10"] = float(np.percentile([p["macro_f1"] for p in patients], 10)) if patients else 0.0
        row["n_patients"] = len(patients)

        out["cohorts"][label] = row

        e = row["ensemble3"]
        print(f"{label}: ens3 MF1 {e['macro_f1']:.4f} MCC {e['mcc']:.4f} ECE {e['ece']:.4f} brier {e['brier']:.4f} | "
              f"s42 MF1 {row['single_seed42']['macro_f1']:.4f} | worst-patient MF1 {row['patient_mf1_worst']:.3f} "
              f"median {row['patient_mf1_median']:.3f} | acc@50%cov {e['acc_at_50pct_coverage']:.3f}")
        if "control" in row:
            print(f"{'':9s} ctrl MF1 {row['control']['macro_f1']:.4f} MCC {row['control']['mcc']:.4f} ECE {row['control']['ece']:.4f}")

    outpath = ROOT / args.out
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2))
    print(f"wrote {outpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
