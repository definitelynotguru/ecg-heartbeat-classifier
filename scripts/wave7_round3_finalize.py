"""Wave 7 round-3 finalization: analyze grid, ensemble-compare, export winner, validate.

Steps:
 1. Leaderboard + seed-ensemble metrics for each streaming arm family from cohort probs.
 2. Paired patient bootstrap: best round-3 streaming ens vs round-1 streaming ens3 (the incumbent).
 3. Export the winner's 3 seed checkpoints to C++ format.
 4. Numeric validation harness invocation instructions (validate_cpp_streaming.py).

Usage: python scripts/wave7_round3_finalize.py --r3-dir /path/to/sphygmos_r3
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ecg_classifier.evaluation.metrics import compute_classification_metrics  # noqa: E402


def ens_metrics(paths, cohort):
    ps, y = [], None
    for p in paths:
        z = np.load(p)
        if f"{cohort}_probs" not in z:
            return None
        ps.append(z[f"{cohort}_probs"])
        y = z[f"{cohort}_y_true"]
    m = compute_classification_metrics(y, np.mean(ps, axis=0).argmax(1))
    return {"macro_f1": round(m["overall"]["macro_f1"], 4), "mcc": round(m["overall"]["mcc"], 4),
            "accuracy": round(m["overall"]["accuracy"], 4),
            "per_class": {k: round(v["f1"], 3) for k, v in m["per_class"].items()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3-dir", required=True)
    ap.add_argument("--r2-dir", default="/Users/devin/sphygmos_artifacts/extracted_r2/sphygmos_r2")
    ap.add_argument("--out", default="artifacts/metrics/wave7_round3_finalize.json")
    args = ap.parse_args()

    r3 = Path(args.r3_dir)
    r2 = Path(args.r2_dir)
    runs = {d.name: d for d in sorted(r3.iterdir()) if d.is_dir() and (d / "cohort_probs.npz").exists()}
    print(f"round-3 runs with probs: {len(runs)}")

    families: dict[str, list[Path]] = {}
    for name, d in sorted(runs.items()):
        key = re.sub(r"__s\d+(?:__nz[\d.]+)?$", "", name)
        nz_tag = "__nz" if re.search(r"__nz[\d.]+$", name) else ""
        families.setdefault(key + nz_tag, []).append(d)
    # round-2 deepnarrow streaming nz s42 completes ONLY its exact-config family
    r2_dn = r2 / "deepnarrow__streaming__aug-strong__fus1__sqrt_inverse__ls0.05__ep70__s42__nz0.5"
    r2_dn_key = "deepnarrow__streaming__aug-strong__fus1__sqrt_inverse__ls0.05__ep70__nz"
    if r2_dn_key in families and r2_dn.exists():
        families[r2_dn_key] = [r2_dn] + families[r2_dn_key]

    out = {"families": {}}
    for fam, dirs in sorted(families.items()):
        paths = [d / "cohort_probs.npz" for d in dirs]
        row = {"n_seeds": len(paths), "runs": [d.name for d in dirs]}
        for cohort in ["ds2_test", "incart", "edb"]:
            m = ens_metrics(paths, cohort)
            if m:
                row[cohort] = m
        out["families"][fam] = row
        line = f"{fam}: seeds={len(paths)}"
        for cohort in ["ds2_test", "incart", "edb"]:
            if cohort in row:
                line += f" | {cohort} MF1 {row[cohort]['macro_f1']:.4f} MCC {row[cohort]['mcc']:.4f}"
        print(line)

    # incumbent reference: round-1 deepnarrow streaming ens3
    r1 = Path("/Users/devin/sphygmos_artifacts/extracted/sphygmos")
    incum_paths = [r1 / f"deepnarrow__streaming__aug-strong__fus1__sqrt_inverse__ls0.05__ep70__s{s}" / "cohort_probs.npz" for s in (42, 43, 44)]
    incum_probs: dict[str, np.ndarray] = {}
    if all(p.exists() for p in incum_paths):
        inc = {}
        for cohort in ["ds2_test", "incart", "edb"]:
            inc[cohort] = ens_metrics(incum_paths, cohort)
        out["incumbent_r1_streaming_ens3"] = inc
        print("incumbent r1 streaming ens3:", {c: inc[c]["macro_f1"] for c in inc if inc[c]})
        for cohort in ["ds2_test", "incart"]:
            ps = [np.load(p)[f"{cohort}_probs"] for p in incum_paths]
            incum_probs[cohort] = np.mean(ps, axis=0)

    # paired patient bootstrap: each streaming ens family vs incumbent, on patient-level MF1 deltas
    def patient_mf1s(y, pred, subs):
        rows = []
        for s in sorted(set(subs.tolist())):
            mask = subs == s
            if mask.sum() < 30:
                continue
            yt, yp = y[mask], pred[mask]
            present = sorted(set(yt.tolist()))
            if len(present) < 2:
                continue
            m = compute_classification_metrics(yt, yp)
            rows.append((s, m["overall"]["macro_f1"]))
        return rows

    rng = np.random.default_rng(42)
    boot = {}
    for fam, row in sorted(out["families"].items()):
        if "streaming" not in fam or row["n_seeds"] < 2:
            continue
        paths = [d / "cohort_probs.npz" for d in families[fam]]
        fam_boot = {}
        for cohort in ["ds2_test", "incart"]:
            if cohort not in incum_probs:
                continue
            z0 = np.load(paths[0])
            key = f"{cohort}_subject_ids" if f"{cohort}_subject_ids" in z0 else f"{cohort}_record_ids"
            if key not in z0:
                continue
            subs = z0[key].astype(str)
            y = z0[f"{cohort}_y_true"]
            ps = [np.load(p)[f"{cohort}_probs"] for p in paths]
            cand_pred = np.mean(ps, axis=0).argmax(1)
            inc_pred = incum_probs[cohort].argmax(1)
            a = dict(patient_mf1s(y, cand_pred, subs))
            b = dict(patient_mf1s(y, inc_pred, subs))
            common = sorted(set(a) & set(b))
            if len(common) < 5:
                continue
            da = np.array([a[s] for s in common])
            db = np.array([b[s] for s in common])
            delta = da - db
            n_boot = 2000
            means = []
            for _ in range(n_boot):
                idx = rng.integers(0, len(common), len(common))
                means.append(float(np.mean(delta[idx])))
            means = np.array(means)
            fam_boot[cohort] = {
                "delta_median_patient_mf1": round(float(np.mean(delta)), 4),
                "ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
                "p_better": round(float((means > 0).mean()), 3),
                "n_patients": len(common),
            }
        if fam_boot:
            boot[fam] = fam_boot
    out["bootstrap_vs_incumbent"] = boot
    for fam, fb in sorted(boot.items()):
        for cohort, r in fb.items():
            print(f"bootstrap {fam} vs incumbent {cohort}: mean patient dMF1 {r['delta_median_patient_mf1']:+.4f} "
                  f"CI {r['ci95']} P(better)={r['p_better']}")

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
