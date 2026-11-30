"""Strictly causal per-patient median beat template and morphology-residual features."""

from __future__ import annotations

import numpy as np

TEMPLATE_SCALAR_NAMES: tuple[str, ...] = (
    "template_corr",
    "qrs_residual_rms",
    "p_wave_residual_rms",
)

NUM_TEMPLATE_SCALARS: int = len(TEMPLATE_SCALAR_NAMES)

DEFAULT_TEMPLATE_SCALARS: np.ndarray = np.array([1.0, 0.0, 0.0], dtype=np.float32)


def compute_record_template_features(
    segments: np.ndarray,
    causal_window: int = 32,
    p_slice: tuple[int, int] = (20, 70),
    qrs_slice: tuple[int, int] = (70, 120),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal (beat - patient_median_template) and 3 scalar morphology residuals.

    For beat i in a chronologically ordered recording:
      - template[i] is the element-wise median of segments[max(0, i - causal_window):i]
        (no future beats leak; beat 0 uses itself so residual is zero).
      - residual[i] = segments[i] - template[i], clipped to [-6.0, 6.0].
      - scalars[i] = [cosine_corr(beat, template), rms(qrs_residual), rms(p_wave_residual)].

    Returns:
      residuals: float32 array of shape (N, L)
      scalars: float32 array of shape (N, 3)
    """
    segs = np.asarray(segments, dtype=np.float32)
    if segs.ndim != 2:
        raise ValueError(f"Expected 2D segments array (N, L), got shape {segs.shape}.")
    n_beats, win_len = segs.shape
    if n_beats == 0:
        return (
            np.empty((0, win_len), dtype=np.float32),
            np.empty((0, NUM_TEMPLATE_SCALARS), dtype=np.float32),
        )

    p0, p1 = max(0, p_slice[0]), min(win_len, p_slice[1])
    q0, q1 = max(0, qrs_slice[0]), min(win_len, qrs_slice[1])

    residuals = np.zeros((n_beats, win_len), dtype=np.float32)
    scalars = np.zeros((n_beats, NUM_TEMPLATE_SCALARS), dtype=np.float32)
    scalars[0] = DEFAULT_TEMPLATE_SCALARS

    for i in range(1, n_beats):
        start = max(0, i - causal_window)
        tmpl = np.median(segs[start:i], axis=0)
        diff = np.clip(segs[i] - tmpl, -6.0, 6.0)
        residuals[i] = diff

        b_norm = float(np.linalg.norm(segs[i]))
        t_norm = float(np.linalg.norm(tmpl))
        if b_norm > 1e-6 and t_norm > 1e-6:
            corr = float(np.dot(segs[i], tmpl) / (b_norm * t_norm))
            corr = float(np.clip(corr, -1.0, 1.0))
        else:
            corr = 0.0

        qrs_rms = float(np.sqrt(np.mean(diff[q0:q1] ** 2))) if q1 > q0 else 0.0
        p_rms = float(np.sqrt(np.mean(diff[p0:p1] ** 2))) if p1 > p0 else 0.0
        scalars[i] = (corr, min(qrs_rms, 5.0), min(p_rms, 5.0))

    return residuals, scalars
