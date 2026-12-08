"""Wave 7 round-3 empirical campaign: noise-augmented streaming ensembles + interaction checks.

Evidence-driven design (round-1 leaderboard readings):
- widek5 offline hit DS2 0.713 (best anywhere) but was never replicated across seeds -> replicate x3.
- NSTDB noise augmentation: real noise records at randomized SNR, robustness lever.
- inversion combo: aug-none + fus0 + ls0.0 jointly (round-1 winners individually, never combined).
- streaming widek5 was only run ep50 vs deepnarrow ep70 -> fair test at ep70.

Idempotent like round 1: existing eval_results.json -> skip.

Usage:
  python scripts/run_wave7_grid3.py --parallel 3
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
logger = logging.getLogger("wave7_grid2")

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "artifacts" / "sphygmos_r3"


def run_name(cfg: dict[str, Any]) -> str:
    base = (
        f"{cfg['variant']}__{cfg.get('contract', 'offline')}__aug-{cfg['aug']}__fus{cfg['fusion']}"
        f"__{cfg['loss']}__ls{cfg['label_smoothing']}__ep{cfg['epochs']}__s{cfg['seed']}"
    )
    if cfg.get("noise_aug", 0.0) > 0:
        base += f"__nz{cfg['noise_aug']}"
    return base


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
        "--noise-aug", str(cfg.get("noise_aug", 0.0)),
        "--outdir", str(outdir),
    ]
    logf = open(outdir / "train.log", "w", encoding="utf-8")
    logger.info("LAUNCH: %s", run_name(cfg))
    return subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=str(ROOT))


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
        still = []
        for p, name in running:
            rc = p.poll()
            if rc is None:
                still.append((p, name))
            else:
                logger.info("DONE %s: %s", name, "OK" if rc == 0 else f"FAIL rc={rc}")
        running = still


def screen_configs() -> list[dict[str, Any]]:
    base = dict(loss="sqrt_inverse", seed=42)
    cfgs = []
    # R3-1: complete the noise-augmented deepnarrow streaming ensemble (round-2 s42 exists)
    for s in (43, 44):
        cfgs.append(dict(base, variant="deepnarrow", contract="streaming", aug="strong", fusion=1, label_smoothing=0.05, epochs=70, seed=s, noise_aug=0.5))
    # R3-2: widek5 streaming + noise augmentation x3 seeds (untested combo; widek5-streaming-no-nz
    # posted the best INCART single anywhere and noise-aug is the strongest generalization lever)
    for s in (42, 43, 44):
        cfgs.append(dict(base, variant="widek5", contract="streaming", aug="strong", fusion=1, label_smoothing=0.05, epochs=70, seed=s, noise_aug=0.5))
    # R3-3: widek5 offline + noise interaction check x2 more seeds (round-2 s42 suggested a regression)
    for s in (43, 44):
        cfgs.append(dict(base, variant="widek5", contract="offline", aug="strong", fusion=1, label_smoothing=0.05, epochs=70, seed=s, noise_aug=0.5))
    # R3-4: canonical offline + noise x2 more seeds (offline ensemble completeness)
    for s in (43, 44):
        cfgs.append(dict(base, variant="canonical", contract="offline", aug="strong", fusion=1, label_smoothing=0.05, epochs=70, seed=s, noise_aug=0.5))
    # R3-5: inversion+nz replication — round-2 s42 posted F-class F1 0.338 on DS2 (4x anything ever
    # measured) plus the best DS2 MF1 single; one seed and a 3-way confound demand replication
    for s in (43, 44):
        cfgs.append(dict(base, variant="canonical", contract="offline", aug="none", fusion=0, label_smoothing=0.0, epochs=70, seed=s, noise_aug=0.5))
    # R3-6: inversion+streaming+nz x3 seeds — if the inversion combo replicates offline, this is the
    # deployment-critical question: does it hold under the strict-causal streaming contract?
    # No existing run covers it (round-2 inversion was offline-only).
    for s in (42, 43, 44):
        cfgs.append(dict(base, variant="deepnarrow", contract="streaming", aug="none", fusion=0, label_smoothing=0.0, epochs=70, seed=s, noise_aug=0.5))
    return cfgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    configs = screen_configs()
    logger.info("wave7 round-2 screen: %d runs", len(configs))
    run_phase(configs, parallel=args.parallel, eval_edb=1)

    # leaderboard
    board: dict[str, Any] = {}
    for cfg in configs:
        res_path = OUT_ROOT / run_name(cfg) / "eval_results.json"
        if res_path.exists():
            board[run_name(cfg)] = json.loads(res_path.read_text())
    (OUT_ROOT / "leaderboard_r2.json").write_text(json.dumps(board, indent=2))
    logger.info("round-2 screen finished in %.1f min; leaderboard at %s", (time.time() - t0) / 60, OUT_ROOT / "leaderboard_r2.json")


if __name__ == "__main__":
    main()
