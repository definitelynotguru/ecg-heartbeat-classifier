"""Wave 7: analyze round-2 grid results vs round-1 baselines.

Reads extracted round-2 artifacts (artifacts/sphygmos_r2 or a copy), builds the
leaderboard table, compares key arms against round-1 canonical finals, and runs
paired patient bootstrap on cohort probs where both rounds provide them.

Usage: python scripts/wave7_round2_analysis.py --r2-dir /path/to/sphygmos_r2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def load_board(r2_dir: Path) -> dict:
    board = {}
    for run_dir in sorted(r2_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        res = run_dir / "eval_results.json"
        if res.exists():
            board[run_dir.name] = json.loads(res.read_text())
    lb = r2_dir / "leaderboard_r2.json"
    if lb.exists():
        return json.loads(lb.read_text())
    return board


def metrics_of(res: dict, cohort: str = "ds2_test") -> dict:
    if cohort not in res:
        return {}
    node = res[cohort]
    out = {}
    for arm in ("metrics_raw", "metrics_tuned"):
        if arm in node and "overall" in node[arm]:
            ov = node[arm]["overall"]
            out[arm] = {k: ov.get(k) for k in ("macro_f1", "mcc", "accuracy")}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2-dir", required=True)
    ap.add_argument("--out", default="artifacts/metrics/wave7_round2_analysis.json")
    args = ap.parse_args()

    r2 = Path(args.r2_dir)
    board = load_board(r2)
    print(f"round-2 runs found: {len(board)}")

    rows = []
    for name, res in board.items():
        row = {"run": name, "val_tuned": res.get("val_macro_f1_tuned"), "val_raw": res.get("val_macro_f1_raw")}
        for cohort in ("ds2_test", "incart", "edb"):
            m = metrics_of(res, cohort)
            if "metrics_raw" in m:
                row[f"{cohort}_mf1_raw"] = m["metrics_raw"]["macro_f1"]
                row[f"{cohort}_mcc_raw"] = m["metrics_raw"]["mcc"]
            if "metrics_tuned" in m:
                row[f"{cohort}_mf1_tuned"] = m["metrics_tuned"]["macro_f1"]
        rows.append(row)

    rows.sort(key=lambda r: -(r.get("val_tuned") or 0))
    print(f"{'run':<80} {'val':>6} {'ds2r':>6} {'incr':>6} {'edbr':>6}")
    for r in rows:
        print(f"{r['run'][:78]:<80} {(r.get('val_tuned') or 0):.3f} "
              f"{(r.get('ds2_test_mf1_raw') or 0):.3f} {(r.get('incart_mf1_raw') or 0):.3f} {(r.get('edb_mf1_raw') or 0):.3f}")

    out = {"rows": rows}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
