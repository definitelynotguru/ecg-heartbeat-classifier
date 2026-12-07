"""Wave 6 paired patient-bootstrap: SphygmosNet (3-seed mean) vs the 9.5k control, per cohort.

Reads cohort_probs.npz artifacts written by the grid runs (they carry per-beat probs,
tuned predictions, and subject ids for ds2_test / incart / edb). The comparison is
paired at the subject level: same beats, same subjects, two systems — the bootstrap
quantifies whether the capacity gap is statistically real per patient, not pooled.

Usage:
  python scripts/wave6_paired_bootstrap.py --artifacts sphygmos_results \
      --out artifacts/metrics/wave6_paired_bootstrap.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ecg_classifier.evaluation.bootstrap import paired_patient_bootstrap_diff_ci  # noqa: E402
from ecg_classifier.evaluation.metrics import compute_classification_metrics  # noqa: E402


def load_run(artifacts: Path, run_name: str) -> dict[str, np.ndarray]:
    path = artifacts / run_name / "cohort_probs.npz"
    if not path.exists():
        cands = sorted(artifacts.rglob(f"{run_name}*/cohort_probs.npz"))
        if not cands:
            raise FileNotFoundError(f"no cohort_probs for {run_name}")
        path = cands[0]
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.keys()}


def seed_mean_pred(artifacts: Path, run_names: list[str], cohort: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average probs across seed runs -> argmax; returns (y_true, pred, subject_ids)."""
    probs_sum = None
    y_true = subj = None
    for rn in run_names:
        d = load_run(artifacts, rn)
        p = d[f"{cohort}_probs"].astype(np.float64)
        probs_sum = p if probs_sum is None else probs_sum + p
        if y_true is None:
            y_true = d[f"{cohort}_y_true"]
            subj = d[f"{cohort}_subject_ids"]
    return y_true, probs_sum.argmax(axis=1).astype(np.int64), subj


def find_runs(board: dict, contract: str, epochs: int, variant: str) -> list[str]:
    out = []
    for phase in ("phase1", "phase2", "phase3", "phase4"):
        for rn in (board.get(phase) or {}):
            if rn.startswith(f"{variant}__{contract}__") and f"__ep{epochs}__" in rn:
                out.append(rn)
    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", default="artifacts/metrics/wave6_paired_bootstrap.json")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    artifacts = Path(args.artifacts)

    board = json.loads((artifacts / "leaderboard.json").read_text())
    sphyg_runs = find_runs(board, "offline", 70, "canonical")
    ctrl_runs = find_runs(board, "offline", 40, "control_cnn")
    if not sphyg_runs or not ctrl_runs:
        print(f"missing runs: sphyg={sphyg_runs} ctrl={ctrl_runs}", file=sys.stderr)
        return 1
    print(f"sphygmos seeds: {sphyg_runs}")
    print(f"control runs: {ctrl_runs}")

    out = {"sphygmos_runs": sphyg_runs, "control_runs": ctrl_runs, "cohorts": {}}
    for cohort, label in (("ds2_test", "DS2_strict"), ("incart", "INCART"), ("edb", "EDB")):
        try:
            y_true, sph_pred, subj = seed_mean_pred(artifacts, sphyg_runs, cohort)
        except FileNotFoundError as e:
            print(f"skip {cohort}: {e}")
            continue
        try:
            _, ctrl_pred, _ = seed_mean_pred(artifacts, ctrl_runs, cohort)
        except FileNotFoundError:
            # single control run fallback
            d = load_run(artifacts, ctrl_runs[0])
            ctrl_pred = d[f"{cohort}_y_pred_tuned"].astype(np.int64)
        if len(ctrl_pred) != len(sph_pred):
            print(f"skip {cohort}: length mismatch {len(ctrl_pred)} vs {len(sph_pred)}")
            continue
        res = paired_patient_bootstrap_diff_ci(y_true, ctrl_pred, sph_pred, subj, n_bootstrap=args.n_boot, seed=42)
        seed_mean_metrics = compute_classification_metrics(y_true, sph_pred)["overall"]
        res["seed_mean_metrics"] = {k: float(v) for k, v in seed_mean_metrics.items() if isinstance(v, (int, float))}
        out["cohorts"][label] = res
        for key, val in res.items():
            if isinstance(val, dict) and "delta" in val:
                print(f"{label} {key}: delta={val['delta']:+.4f} [{val.get('ci_lo', 0):+.4f},{val.get('ci_hi', 0):+.4f}]")

    outpath = ROOT / args.out
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2, default=str))
    print(f"wrote {outpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
