"""Wave 6 finalize: integrate trained SphygmosNet artifacts into the repo end-to-end.

One-command pipeline once the GPU campaign zip lands:
  1. extract artifacts, read leaderboard, identify winners (offline + streaming contracts)
  2. export the best streaming checkpoint to C++ format -> assets/exported/sphygmos_stream.{bin,txt}
  3. validate the C++ runtime numerics on the TRAINED weights (not random init)
  4. validate end-to-end C++ streaming parity on record 200 vs python reference
  5. run the full joint system evaluation (mitdb + incartdb) with the trained streaming model
  6. emit artifacts/wave6_results.json — the single source for README/dashboard/plates

Usage:
  python scripts/wave6_finalize.py --artifacts /path/to/sphygmos_results/
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _extract_cfg(payload: dict):
    """Checkpoints store the architecture as model_payload['sphygmos_config'] dict."""
    from ecg_classifier.models.sphygmosnet import SphygmosConfig

    mp = payload.get("model_payload", {})
    d = mp.get("sphygmos_config") or mp.get("config") or payload.get("config")
    if isinstance(d, SphygmosConfig):
        return d
    if isinstance(d, dict):
        return SphygmosConfig.from_dict(d)
    raise KeyError(f"no sphygmos config in checkpoint payload keys={list(payload.keys())}")


def _iter_rows(board: dict) -> list[tuple[str, str, dict]]:
    """Yield (phase, run_name, row) from the phase-grouped leaderboard format."""
    out = []
    for phase in ("phase1", "phase2", "phase3", "phase4"):
        sect = board.get(phase)
        if isinstance(sect, dict):
            for run_name, row in sect.items():
                if isinstance(row, dict):
                    out.append((phase, run_name, row))
    return out


def find_streaming_winner(artifacts: Path) -> dict:
    """Pick the streaming-contract run with the best tuned validation macro F1.

    Preference order: 70-epoch final-seed streaming runs (phase 4b) > any streaming run.
    Run names encode the contract: '<variant>__streaming__aug-...__ep70__s42'.
    """
    board = json.loads((artifacts / "leaderboard.json").read_text())
    rows = [(ph, rn, r) for ph, rn, r in _iter_rows(board) if "__streaming__" in rn]
    if not rows:
        raise RuntimeError("no streaming-contract runs in leaderboard")
    finals = [t for t in rows if "__ep70__" in t[1]] or rows
    key = "val_macro_f1_tuned"
    best = max(finals, key=lambda t: t[2].get(key, 0.0))
    out = dict(best[2])
    out["run_name"] = best[1]
    out["phase"] = best[0]
    return out


def find_offline_rows(artifacts: Path) -> dict[str, dict]:
    """All offline-contract rows keyed by run name (for the README benchmark table)."""
    board = json.loads((artifacts / "leaderboard.json").read_text())
    return {rn: dict(r, phase=ph) for ph, rn, r in _iter_rows(board) if "__offline__" in rn or "__streaming__" not in rn}


def load_run_multipliers(ckpt_path: Path) -> list[float] | None:
    """Validation-tuned class multipliers live in the run dir's eval_results.json."""
    er = ckpt_path.parent / "eval_results.json"
    if not er.exists():
        return None
    try:
        d = json.loads(er.read_text())
        mult = d.get("class_multipliers")
        if mult and len(mult) == 4:
            return [float(m) for m in mult]
    except Exception:
        pass
    return None


def export_streaming_checkpoint(ckpt_path: Path, out_prefix: Path) -> list[float] | None:
    import torch

    from ecg_classifier.models.sphygmosnet import SphygmosNet
    from export_sphygmos import export_model

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = _extract_cfg(payload)
    model = SphygmosNet(cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    mult = load_run_multipliers(ckpt_path)
    export_model(model, out_prefix, input_length=108, class_multipliers=mult)
    print(f"exported {ckpt_path} -> {out_prefix}.{{bin,txt}} (multipliers={'baked' if mult else 'none'})")
    return mult


def run(cmd: list[str], label: str) -> str:
    print(f"[finalize] {label}...", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    if res.returncode != 0:
        print(res.stdout[-1500:])
        print(res.stderr[-1500:])
        raise RuntimeError(f"{label} failed")
    return res.stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True, help="dir with leaderboard.json + run subdirs")
    ap.add_argument("--skip-joint", action="store_true")
    args = ap.parse_args()
    artifacts = Path(args.artifacts)

    out: dict = {"artifacts": str(artifacts)}

    # 1. leaderboard summary
    board = json.loads((artifacts / "leaderboard.json").read_text())
    out["leaderboard"] = board
    out["offline_rows"] = find_offline_rows(artifacts)
    winner = find_streaming_winner(artifacts)
    out["streaming_winner"] = winner
    print(f"streaming winner: {winner.get('run_name')} valMF1tuned={winner.get('val_macro_f1_tuned', winner.get('val_macro_f1'))}")

    # 2. export streaming checkpoint
    ckpt = artifacts / winner["run_name"] / "best_model.pt"
    if not ckpt.exists():
        cands = sorted(artifacts.rglob(f"{winner['run_name']}*/best_model.pt")) or sorted(artifacts.rglob("*streaming*/best_model.pt")) or sorted(artifacts.rglob("best_model.pt"))
        if not cands:
            raise RuntimeError(f"no checkpoint found for {winner['run_name']}")
        ckpt = cands[0]
    print(f"checkpoint: {ckpt}")
    prefix = ROOT / "assets" / "exported" / "sphygmos_stream"
    mult = export_streaming_checkpoint(ckpt, prefix)
    out["exported_prefix"] = str(prefix)
    out["class_multipliers_baked"] = mult

    # 3. numeric validation on TRAINED weights: torch forward vs cpp cli, random inputs
    print("[finalize] cpp numeric validation on trained weights...", flush=True)
    import platform
    import tempfile

    import torch

    from ecg_classifier.models.sphygmosnet import SphygmosNet

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = _extract_cfg(payload)
    model = SphygmosNet(cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 108), dtype=np.float32) * 0.5
    aux = rng.standard_normal((int(cfg.num_aux),), dtype=np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)[None], torch.from_numpy(aux)[None])[0].numpy()
    if mult is not None:
        ref = ref + np.log(np.clip(np.asarray(mult, dtype=np.float64), 1e-6, None)).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        x.astype("<f4").tofile(td / "x.bin")
        aux.astype("<f4").tofile(td / "aux.bin")
        cli = td / "sphygmos-cli"
        cmd = ["c++", "-O3", "-std=c++17"]
        if platform.system() == "Darwin":
            cmd += ["-march=native", "-DSPHYG_USE_ACCELERATE", "-framework", "Accelerate"]
        cmd += [str(ROOT / "cpp" / "sphygmos_runtime.cpp"), str(ROOT / "cpp" / "sphygmos_cli.cpp"), "-o", str(cli)]
        subprocess.run(cmd, check=True, capture_output=True)
        ref.astype("<f4").tofile(td / "ref.bin")
        res = subprocess.run(
            [str(cli), "--weights", str(prefix), "--input", str(td / "x.bin"), "--aux", str(td / "aux.bin"),
             "--expect", str(td / "ref.bin")],
            capture_output=True, text=True,
        )
        line = [l for l in res.stdout.strip().splitlines() if l.startswith("max_abs_diff=")]
        diff = float(line[0].split("=")[1]) if line else 1.0
    out["trained_cpp_max_abs_diff"] = diff
    print(f"[finalize] trained-weights cpp diff: {diff:.2e}")
    if diff > 1e-3:
        raise RuntimeError(f"trained-weight cpp parity FAILED: {diff}")

    # 4. end-to-end streaming parity (uses its own random model; optional but fast)
    parity = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_cpp_streaming.py")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    out["streaming_parity"] = "PASSED" if "STREAM VALIDATION PASSED" in parity.stdout else "FAILED"

    # 5. joint system evaluation with trained weights — single-lead vs union arbitration
    if not args.skip_joint:
        joint_out = {}
        for mode, extra in (("single", []), ("union", ["--union"])):
            joint_path = ROOT / "artifacts" / f"wave6_joint_eval_{mode}.json"
            run(
                [sys.executable, str(ROOT / "scripts" / "evaluate_joint_system.py"),
                 "--weights", str(prefix), "--out", str(joint_path), "--cohorts", "mitdb", "incartdb", "edb"] + extra,
                f"joint system evaluation ({mode} detection, mitdb + incartdb + edb)",
            )
            joint_out[mode] = json.loads(joint_path.read_text())
        # arbitration: pick per cohort the mode with better joint event-level macro F1
        arb = {}
        for cohort in ("mitdb", "incartdb", "edb"):
            row = {}
            for mode in ("single", "union"):
                c = joint_out[mode].get(cohort)
                if c is not None:
                    row[mode] = c["joint_event_level"]["macro_f1"]
            if len(row) == 2:
                arb[cohort] = {
                    "single_joint_mf1": row["single"], "union_joint_mf1": row["union"],
                    "winner": "union" if row["union"] > row["single"] else "single",
                    "delta": row["union"] - row["single"],
                }
        out["joint_eval"] = joint_out
        out["joint_arbitration"] = arb
        print(f"[finalize] joint arbitration: {json.dumps(arb)}")

    # 6. paired patient bootstrap: sphygmosnet (3-seed mean) vs 9.5k control
    try:
        run(
            [sys.executable, str(ROOT / "scripts" / "wave6_paired_bootstrap.py"),
             "--artifacts", str(artifacts)],
            "paired patient bootstrap sphygmosnet vs control",
        )
        pb = ROOT / "artifacts" / "metrics" / "wave6_paired_bootstrap.json"
        if pb.exists():
            out["paired_bootstrap"] = json.loads(pb.read_text())
    except RuntimeError as e:
        print(f"[finalize] paired bootstrap skipped: {e}")

    (ROOT / "artifacts").mkdir(exist_ok=True)
    final_path = ROOT / "artifacts" / "wave6_results.json"
    final_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"wrote {final_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
