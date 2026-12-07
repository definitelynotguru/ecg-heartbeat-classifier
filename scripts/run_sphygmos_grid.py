"""SphygmosNet empirical campaign orchestrator.

Runs the full experiment grid as subprocesses on one GPU with idempotent restarts
(a run whose eval_results.json already exists is skipped), then writes a leaderboard.

Phases:
  1. Architecture screen (canonical / widek5 / deepnarrow / control_cnn), fixed protocol.
  2. Protocol ablation on the winning architecture (aug, fusion, loss, label smoothing).
  3. Final config x 3 seeds with full evaluation incl. EDB.

Usage:
  python scripts/run_sphygmos_grid.py --parallel 3
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("sphygmos_grid")

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "artifacts" / "sphygmos"


def run_name(cfg: dict[str, Any]) -> str:
    contract = cfg.get("contract", "offline")
    return (
        f"{cfg['variant']}__{contract}__aug-{cfg['aug']}__fus{cfg['fusion']}__{cfg['loss']}"
        f"__ls{cfg['label_smoothing']}__ep{cfg['epochs']}__s{cfg['seed']}"
    )


def launch(cfg: dict[str, Any], eval_edb: int) -> subprocess.Popen | None:
    outdir = OUT_ROOT / run_name(cfg)
    if (outdir / "eval_results.json").exists():
        logger.info("SKIP (done): %s", run_name(cfg))
        return None
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_sphygmos.py"),
        "--variant", cfg["variant"],
        "--aug", cfg["aug"],
        "--fusion", str(cfg["fusion"]),
        "--loss", cfg["loss"],
        "--label-smoothing", str(cfg["label_smoothing"]),
        "--epochs", str(cfg["epochs"]),
        "--seed", str(cfg["seed"]),
        "--eval-edb", str(eval_edb),
        "--contract", str(cfg.get("contract", "offline")),
        "--outdir", str(outdir),
    ]
    log_path = outdir / "train.log"
    logger.info("LAUNCH: %s", run_name(cfg))
    logf = open(log_path, "w", encoding="utf-8")
    return subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=str(ROOT))


def wait_all(procs: list[tuple[subprocess.Popen, str]]) -> None:
    for p, name in procs:
        rc = p.wait()
        status = "OK" if rc == 0 else f"FAIL rc={rc}"
        logger.info("DONE %s: %s", name, status)


def run_phase(configs: list[dict[str, Any]], parallel: int, eval_edb: int) -> None:
    pending = list(configs)
    running: list[tuple[subprocess.Popen, str]] = []
    while pending or running:
        while pending and len(running) < parallel:
            cfg = pending.pop(0)
            p = launch(cfg, eval_edb=eval_edb)
            if p is not None:
                running.append((p, run_name(cfg)))
        time.sleep(5)
        still: list[tuple[subprocess.Popen, str]] = []
        for p, name in running:
            rc = p.poll()
            if rc is None:
                still.append((p, name))
            else:
                logger.info("DONE %s: %s", name, "OK" if rc == 0 else f"FAIL rc={rc}")
        running = still


def load_result(cfg: dict[str, Any]) -> dict[str, Any] | None:
    path = OUT_ROOT / run_name(cfg) / "eval_results.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def score(res: dict[str, Any]) -> float:
    return float(res["val_macro_f1_tuned"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--skip-phase1", action="store_true")
    args = ap.parse_args()

    base = dict(aug="light", fusion=1, loss="sqrt_inverse", label_smoothing=0.05, epochs=40, seed=42)
    t0 = time.time()

    # Kick off EDB preparation in the background immediately: it is download-bound and
    # only needed at phase-3 evaluation time, by which point it will long be finished.
    edb_npz = ROOT / "data" / "processed" / "edb.npz"
    if not edb_npz.exists():
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        edb_cmd = [
            sys.executable, "-c",
            "from ecg_classifier.data.external_dbs import prepare_external_database; "
            "prepare_external_database(db_name='edb', raw_dir='data/raw/edb', "
            "processed_path='data/processed/edb.npz', metadata_path='data/metadata/edb_audit.json')",
        ]
        edb_log = open(OUT_ROOT / "edb_prepare.log", "w", encoding="utf-8")
        subprocess.Popen(edb_cmd, stdout=edb_log, stderr=subprocess.STDOUT, cwd=str(ROOT))
        logger.info("EDB preparation started in background (needed only at phase 3).")

    # ---------------- Phase 1: architecture screen ----------------
    p1_configs = [dict(base, variant=v) for v in ["canonical", "widek5", "deepnarrow", "control_cnn"]]
    if not args.skip_phase1:
        logger.info("=== PHASE 1: architecture screen (%d runs) ===", len(p1_configs))
        run_phase(p1_configs, parallel=args.parallel, eval_edb=0)

    p1_results = {c["variant"]: load_result(c) for c in p1_configs}
    scored = {v: r for v, r in p1_results.items() if r is not None and v != "control_cnn"}
    if not scored:
        logger.error("No successful sphygmos phase-1 runs; aborting.")
        sys.exit(1)
    winner = max(scored, key=lambda v: score(scored[v]))
    logger.info("Phase 1 winner: %s (tuned val MF1 %.4f)", winner, score(scored[winner]))
    for v, r in sorted(p1_results.items()):
        if r:
            logger.info(
                "  %-12s valMF1tuned=%.4f ds2MF1=%.4f ds2MCC=%.4f incMF1=%.4f incMCC=%.4f",
                v, r["val_macro_f1_tuned"], r["ds2_test"]["metrics_tuned"]["overall"]["macro_f1"],
                r["ds2_test"]["metrics_tuned"]["overall"]["mcc"],
                r["incart"]["metrics_tuned"]["overall"]["macro_f1"],
                r["incart"]["metrics_tuned"]["overall"]["mcc"],
            )

    # ---------------- Phase 2: protocol ablation on winner ----------------
    p2_configs = [
        dict(base, variant=winner, aug="none"),
        dict(base, variant=winner, aug="strong"),
        dict(base, variant=winner, fusion=0),
        dict(base, variant=winner, loss="focal_sqrt_inverse"),
        dict(base, variant=winner, label_smoothing=0.0),
    ]
    logger.info("=== PHASE 2: protocol ablation on %s (%d runs) ===", winner, len(p2_configs))
    run_phase(p2_configs, parallel=args.parallel, eval_edb=0)

    p2_rows: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    base_cfg = dict(base, variant=winner)
    base_res = load_result(base_cfg)
    if base_res is not None:
        p2_rows.append(("base(aug=light,fus=1,sqrt,ls.05)", base_cfg, base_res))
    for c in p2_configs:
        r = load_result(c)
        if r is not None:
            tag = f"aug={c['aug']},fus={c['fusion']},{c['loss']},ls{c['label_smoothing']}"
            p2_rows.append((tag, c, r))
    best_cfg, best_score = base_cfg, score(base_res) if base_res else -1.0
    for tag, c, r in p2_rows:
        s = score(r)
        logger.info("  %-40s valMF1tuned=%.4f", tag, s)
        if s > best_score:
            best_score, best_cfg = s, c
    logger.info("Phase 2 winner config: %s (valMF1tuned=%.4f)", best_cfg, best_score)

    # ---------------- Phase 3: final config x 3 seeds, full eval ----------------
    final = dict(best_cfg, epochs=70)
    p3_configs = [dict(final, seed=s) for s in (42, 43, 44)]
    logger.info("=== PHASE 3: final seeds (%d runs) ===", len(p3_configs))
    run_phase(p3_configs, parallel=args.parallel, eval_edb=1)

    # ---------------- Phase 4: strict-causal streaming contract campaign ----------------
    # Same architecture family, deployment contract: 108-sample causal windows + 7 aux.
    # Protocol transfers the offline phase-2 winner config (documented assumption);
    # architecture is re-screened because the input contract changes drastically.
    stream_base = dict(best_cfg, contract="streaming", epochs=50, seed=42)
    p4_screen = [dict(stream_base, variant=v) for v in ["canonical", "widek5", "deepnarrow"]]
    logger.info("=== PHASE 4a: streaming architecture screen (%d runs) ===", len(p4_screen))
    run_phase(p4_screen, parallel=args.parallel, eval_edb=0)

    p4_scored: dict[str, dict[str, Any]] = {}
    for c in p4_screen:
        r = load_result(c)
        if r is not None:
            p4_scored[c["variant"]] = r
    if p4_scored:
        swinner = max(p4_scored, key=lambda v: score(p4_scored[v]))
        logger.info("Phase 4a streaming winner: %s", swinner)
        p4_final = [dict(stream_base, variant=swinner, epochs=70, seed=sd) for sd in (42, 43, 44)]
        logger.info("=== PHASE 4b: streaming final seeds (%d runs) ===", len(p4_final))
        run_phase(p4_final, parallel=args.parallel, eval_edb=1)
    else:
        swinner = None
        p4_final = []
        logger.error("phase 4a produced no results; skipping 4b")

    leaderboard: dict[str, Any] = {"phase1": {}, "phase2": {}, "phase3": {}, "phase4": {}, "winner_config": best_cfg, "streaming_winner": swinner}
    for c in p1_configs:
        r = load_result(c)
        if r:
            leaderboard["phase1"][run_name(c)] = _summary_row(r)
    for c in p2_configs:
        r = load_result(c)
        if r:
            leaderboard["phase2"][run_name(c)] = _summary_row(r)
    for c in p3_configs:
        r = load_result(c)
        if r:
            leaderboard["phase3"][run_name(c)] = _summary_row(r)
    for c in p4_screen + p4_final:
        r = load_result(c)
        if r:
            leaderboard["phase4"][run_name(c)] = _summary_row(r)

    leaderboard["total_hours"] = round((time.time() - t0) / 3600.0, 3)
    out = OUT_ROOT / "leaderboard.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    logger.info("Leaderboard written to %s (%.2f h total)", out, leaderboard["total_hours"])
    print(json.dumps(leaderboard["phase3"], indent=2))


def _summary_row(r: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "val_macro_f1_tuned": r["val_macro_f1_tuned"],
        "params": r["trainable_parameters"],
        "train_seconds": round(r["train_seconds"], 1),
    }
    for cohort in ("ds2_test", "incart", "edb"):
        if cohort in r:
            o = r[cohort]["metrics_tuned"]["overall"]
            row[cohort] = {
                "acc": round(o["accuracy"], 4),
                "macro_f1": round(o["macro_f1"], 4),
                "mcc": round(o["mcc"], 4),
                "S_se": round(r[cohort]["ec57_tuned"]["S"]["Se"], 4),
                "S_pp": round(r[cohort]["ec57_tuned"]["S"]["+P"], 4),
                "V_se": round(r[cohort]["ec57_tuned"]["V"]["Se"], 4),
                "V_pp": round(r[cohort]["ec57_tuned"]["V"]["+P"], 4),
                "F_se": round(r[cohort]["ec57_tuned"]["F"]["Se"], 4),
                "F_pp": round(r[cohort]["ec57_tuned"]["F"]["+P"], 4),
                "S_fph": round(r[cohort]["alarm_tuned"]["pooled_fp_per_hour"]["S"], 2),
            }
    return row


if __name__ == "__main__":
    main()
