"""Validate the C++ SphygmosNet runtime numerically against PyTorch.

Exports a random-init SphygmosNet (BN running stats randomized so folding is
genuinely exercised), generates deterministic random inputs, computes reference
logits with PyTorch in eval mode, compiles the C++ runtime, runs it, and compares.
Exit 0 iff max abs diff < 1e-3.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from ecg_classifier.models.sphygmosnet import SphygmosNet

ROOT = Path(__file__).resolve().parent.parent
WORK = Path("/tmp/sphygmos_cpp_validation")


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)

    # 1. export random-init weights (fixed seed)
    prefix = WORK / "weights"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_sphygmos.py"), "--out", str(prefix), "--seed", "0"],
        check=True,
        capture_output=True,
    )

    # 2. rebuild the same random model in torch and compute reference logits
    torch.manual_seed(0)
    model = SphygmosNet()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.running_mean.uniform_(-0.3, 0.3)
            m.running_var.uniform_(0.5, 1.5)
    model.eval()

    rng = np.random.default_rng(42)
    x = rng.standard_normal((2, 256), dtype=np.float32) * 0.5
    aux = rng.standard_normal((9,), dtype=np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(x)[None], torch.from_numpy(aux)[None])[0].numpy()

    x.astype("<f4").tofile(WORK / "x.bin")
    aux.astype("<f4").tofile(WORK / "aux.bin")
    logits.astype("<f4").tofile(WORK / "ref_logits.bin")

    # 3. compile C++
    binary = WORK / "sphygmos-cli"
    import platform

    compile_cmd = ["c++", "-O3", "-std=c++17"]
    if platform.system() == "Darwin":
        compile_cmd += ["-march=native", "-DSPHYG_USE_ACCELERATE", "-framework", "Accelerate"]
    compile_cmd += [
        str(ROOT / "cpp" / "sphygmos_runtime.cpp"),
        str(ROOT / "cpp" / "sphygmos_cli.cpp"),
        "-o", str(binary),
    ]
    subprocess.run(compile_cmd, check=True)

    # 4. run and compare
    res = subprocess.run(
        [str(binary), "--weights", str(prefix), "--input", str(WORK / "x.bin"),
         "--aux", str(WORK / "aux.bin"), "--expect", str(WORK / "ref_logits.bin")],
        capture_output=True,
        text=True,
    )
    print(res.stdout.strip())
    if res.returncode != 0:
        print("VALIDATION FAILED", res.stderr)
        return 1
    print("VALIDATION PASSED: C++ runtime matches PyTorch reference")

    # 5. benchmark
    bench = subprocess.run(
        [str(binary), "--weights", str(prefix), "--input", str(WORK / "x.bin"),
         "--aux", str(WORK / "aux.bin"), "--bench", "200"],
        capture_output=True,
        text=True,
    )
    print(bench.stdout.strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
