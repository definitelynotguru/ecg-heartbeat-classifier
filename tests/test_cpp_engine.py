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
