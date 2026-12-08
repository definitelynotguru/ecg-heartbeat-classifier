"""C++ engine tests: numeric parity of the dependency-free runtime with PyTorch,
and end-to-end streaming pipeline validation when MIT-BIH raw data is present.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.slow
def test_cpp_inference_engine_numeric_parity() -> None:
    """The C++ op-tape runtime must reproduce PyTorch logits within 1e-3 (typically ~3e-8)."""
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_cpp_engine.py")],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(ROOT),
    )
    assert "VALIDATION PASSED" in res.stdout, f"engine validation failed:\n{res.stdout}\n{res.stderr}"


@pytest.mark.slow
def test_cpp_streaming_pipeline_numeric_parity() -> None:
    """Full streaming chain (WFDB -> causal QRS -> features -> inference) matches Python reference."""
    if not (ROOT / "data" / "raw" / "mitdb" / "200.hea").exists():
        pytest.skip("MIT-BIH raw data not present (CI runs the inference parity test only)")
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_cpp_streaming.py")],
        capture_output=True,
        text=True,
        timeout=900,
        cwd=str(ROOT),
    )
    assert "STREAM VALIDATION PASSED" in res.stdout, f"streaming validation failed:\n{res.stdout}\n{res.stderr}"


@pytest.mark.slow
def test_cpp_ensemble_averaging_parity() -> None:
    """Multi-weight ensemble output must equal the mean of the individual single-weight runs."""
    if not (ROOT / "data" / "raw" / "mitdb" / "200.hea").exists():
        pytest.skip("MIT-BIH raw data not present")
    prefixes = [ROOT / "assets" / "exported" / f"sphygmos_stream_s{s}" for s in (42, 43, 44)]
    if not all((p.parent / (p.name + ".bin")).exists() for p in prefixes):
        pytest.skip("exported seed weights not present")
    import csv
    import numpy as np

    binary = ROOT / "cpp" / "sphygmos-stream"
    if not binary.exists():
        subprocess.run(["make", "sphygmos-stream"], cwd=str(ROOT / "cpp"), check=True, capture_output=True)

    def run(weights: str, out: Path) -> np.ndarray:
        subprocess.run(
            [str(binary), "--weights", weights, "--record", str(ROOT / "data" / "raw" / "mitdb" / "200"),
             "--max-beats", "100", "--out", str(out), "--quiet"],
            check=True, capture_output=True, cwd=str(ROOT),
        )
        rows = list(csv.DictReader(open(out)))
        return np.array([[float(r[f"p{c}"]) for c in "NSVF"] for r in rows])

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        singles = [run(str(p), Path(td) / f"s{i}.csv") for i, p in enumerate(prefixes)]
        ens = run(",".join(str(p) for p in prefixes), Path(td) / "ens.csv")
    mean_single = sum(singles) / len(singles)
    assert np.abs(mean_single - ens).max() < 1e-5
    assert (mean_single.argmax(1) == ens.argmax(1)).all()
