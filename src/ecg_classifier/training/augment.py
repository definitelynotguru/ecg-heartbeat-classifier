"""GPU batch augmentation for beat-level ECG training.

All ops are torch-native and applied batch-wise on device. Geometric transforms
(time shift, amplitude scale, polarity flip, baseline wander) are applied consistently
across all input channels; additive Gaussian noise is applied to the raw waveform
channel only (channel 0), because the template-residual channel is derived from
cleaner per-patient morphology and would not accumulate independent sensor noise.
"""

from __future__ import annotations

import math

import torch


def augment_batch(
    x: torch.Tensor,
    strength: str = "light",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply random augmentation to a batch of shape (B, C, L). Returns a new tensor.

    strength:
    - 'none': return input unchanged
    - 'light': shift +/-12, scale U(0.9, 1.1), noise sigma up to 0.02, flip p=0.2, wander amp up to 0.05
    - 'strong': shift +/-24, scale U(0.8, 1.25), noise sigma up to 0.05, flip p=0.35, wander amp up to 0.12
    """
    if strength == "none":
        return x
    if strength not in ("light", "strong"):
        raise ValueError(f"Unknown augmentation strength: {strength!r}")

    b, c, length = x.shape
    device = x.device
    out = x.clone()

    if strength == "light":
        max_shift, scale_lo, scale_hi = 12, 0.9, 1.1
        noise_max, flip_p, wander_max = 0.02, 0.2, 0.05
    else:
        max_shift, scale_lo, scale_hi = 24, 0.8, 1.25
        noise_max, flip_p, wander_max = 0.05, 0.35, 0.12

    # Circular time shift (same shift for all channels of a beat)
    shifts = torch.randint(-max_shift, max_shift + 1, (b,), device=device, generator=generator)
    idx = (torch.arange(length, device=device)[None, :] - shifts[:, None]) % length
    out = torch.gather(out, 2, idx[:, None, :].expand(-1, c, -1))

    # Amplitude scale per beat
    scales = torch.rand(b, 1, 1, device=device, generator=generator) * (scale_hi - scale_lo) + scale_lo
    out = out * scales

    # Polarity flip per beat
    flips = (torch.rand(b, 1, 1, device=device, generator=generator) < flip_p).float() * -2.0 + 1.0
    out = out * flips

    # Additive Gaussian noise on the raw waveform channel only
    sigmas = torch.rand(b, 1, 1, device=device, generator=generator) * noise_max
    noise = torch.randn(b, 1, length, device=device, generator=generator) * sigmas
    out[:, 0:1, :] = out[:, 0:1, :] + noise

    # Baseline wander: low-frequency sinusoid with random phase/frequency/amplitude (all channels)
    amps = torch.rand(b, 1, 1, device=device, generator=generator) * wander_max
    freqs = torch.rand(b, 1, 1, device=device, generator=generator) * 1.5 + 0.3  # Hz-scale cycles per window
    phases = torch.rand(b, 1, 1, device=device, generator=generator) * 2.0 * math.pi
    t = torch.arange(length, device=device, dtype=torch.float32)[None, None, :] / float(length)
    wander = amps * torch.sin(2.0 * math.pi * freqs * t + phases)
    out = out + wander

    return out
