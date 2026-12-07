"""P2: Unsupervised per-patient online adaptation for beat classification.

Motivation: the enrolled mode (5 minutes of *labeled* beats) recovers a large fraction of
inter-patient shift, but labels are expensive. This module measures how much of that gain is
recoverable with *zero labels* using only causal, deployable arithmetic on the model's own
outputs. Every mechanism is strictly causal: the decision for beat i reads only beats 0..i
(prefix-invariance is unit-tested).

Mechanisms (all optional, independently toggleable):

1. **PriorAdapter** — tracks the patient's empirical class distribution from confident
   argmax predictions and applies a log-prior correction:
       logit_c += alpha * (log pi_patient[c] - log pi_global[c])
   Physiological basis: rhythm phenotypes are patient-specific (bigeminy, persistent SVT);
   a patient-specific prior is legitimate signal, but uncontrolled feedback collapse
   (rich-get-richer) is the known failure mode — mitigated by a confidence gate, a warmup
   period, a floor on pi, and a bounded alpha.

2. **PrototypeAdapter** — maintains per-class exponential moving-average centroids in
   morphology space (the z-scored beat window) from confident predictions, and adds a
   similarity correction:
       logit_c += beta * cosine(x - centroid_dominant, centroid_c - centroid_dominant)
   Physiological basis: inter-patient morphology shift is the dominant error source;
   the patient's own PVC shape is self-consistent even when it differs from the
   population mean. Confirmation bias is the known failure mode — mitigated by a high
   confidence gate and centroid freeze until each class has `min_count` members.

3. **AmplitudeAdapter** — rescales the input window by the patient's running robust
   amplitude scale (median absolute peak over the last `win` beats) before inference.
   This changes model *inputs* rather than logits, so it requires re-inference and is
   evaluated in the harness, not here.

Every adapter exposes `update(x, probs)` after each decision and `correct(logits, x)`
before it. State is per-patient, never shared across patients or records.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NUM_CLASSES = 4


@dataclass
class PriorAdapter:
    """Causal class-prior correction from confident predictions (feedback-bounded)."""

    alpha: float = 0.5
    conf_gate: float = 0.7
    warmup: int = 30
    ema_halflife: float = 64.0
    pi_floor: float = 1e-3
    alpha_cap: float = 1.5
    pi_global: np.ndarray = field(default_factory=lambda: np.array([0.887, 0.037, 0.067, 0.009], dtype=np.float64))

    def __post_init__(self) -> None:
        self.counts = np.zeros(NUM_CLASSES, dtype=np.float64)
        self.n_seen = 0
        self._decay = 0.5 ** (1.0 / self.ema_halflife)

    def update(self, probs: np.ndarray) -> None:
        pred = int(np.argmax(probs))
        if float(probs[pred]) >= self.conf_gate:
            self.counts *= self._decay
            self.counts[pred] += 1.0 - self._decay
        self.n_seen += 1

    def correct(self, logits: np.ndarray) -> np.ndarray:
        if self.n_seen < self.warmup or self.counts.sum() < 1e-9:
            return logits
        pi_pat = self.counts / self.counts.sum()
        pi_pat = np.clip(pi_pat, self.pi_floor, 1.0)
        pi_glb = np.clip(self.pi_global, self.pi_floor, 1.0)
        delta = np.log(pi_pat) - np.log(pi_glb)
        delta = np.clip(delta, -self.alpha_cap, self.alpha_cap)
        return logits + self.alpha * delta.astype(np.float64)


@dataclass
class PrototypeAdapter:
    """Causal per-class morphology centroid correction (confirmation-bias-bounded)."""

    beta: float = 0.5
    conf_gate: float = 0.85
    warmup: int = 30
    ema_halflife: float = 32.0
    min_count: float = 3.0

    def __post_init__(self) -> None:
        self.centroids: dict[int, np.ndarray] = {}
        self.counts = np.zeros(NUM_CLASSES, dtype=np.float64)
        self.n_seen = 0
        self._decay = 0.5 ** (1.0 / self.ema_halflife)

    def update(self, x: np.ndarray, probs: np.ndarray) -> None:
        pred = int(np.argmax(probs))
        self.n_seen += 1
        if float(probs[pred]) < self.conf_gate:
            return
        x = np.asarray(x, dtype=np.float64)
        if pred in self.centroids:
            self.centroids[pred] = self._decay * self.centroids[pred] + (1.0 - self._decay) * x
        else:
            self.centroids[pred] = x.copy()
        self.counts *= self._decay
        self.counts[pred] += 1.0 - self._decay

    def correct(self, logits: np.ndarray, x: np.ndarray) -> np.ndarray:
        if self.n_seen < self.warmup or len(self.centroids) < 2:
            return logits
        x = np.asarray(x, dtype=np.float64)
        # reference: dominant class centroid (largest count)
        dom = int(np.argmax([self.counts[c] if c in self.centroids else -1.0 for c in range(NUM_CLASSES)]))
        if dom not in self.centroids:
            return logits
        x_c = x - self.centroids[dom]
        nx = np.linalg.norm(x_c)
        if nx < 1e-9:
            return logits
        out = logits.copy().astype(np.float64)
        for c, cen in self.centroids.items():
            if c == dom or self.counts[c] < self.min_count:
                continue
            d = cen - self.centroids[dom]
            nd = np.linalg.norm(d)
            if nd < 1e-9:
                continue
            sim = float(np.dot(x_c, d) / (nx * nd))
            out[c] += self.beta * sim
        return out


@dataclass
class AdaptationConfig:
    """Sweepable configuration; every field is frozen on validation before test use."""

    use_prior: bool = True
    use_prototype: bool = True
    prior_alpha: float = 0.5
    prior_conf_gate: float = 0.7
    prior_warmup: int = 30
    proto_beta: float = 0.5
    proto_conf_gate: float = 0.85
    proto_warmup: int = 30


class OnlinePatientAdapter:
    """Composed causal adapter; correct() then update() per beat, strictly in order."""

    def __init__(self, cfg: AdaptationConfig) -> None:
        self.cfg = cfg
        self.prior = PriorAdapter(alpha=cfg.prior_alpha, conf_gate=cfg.prior_conf_gate, warmup=cfg.prior_warmup) if cfg.use_prior else None
        self.proto = PrototypeAdapter(beta=cfg.proto_beta, conf_gate=cfg.proto_conf_gate, warmup=cfg.proto_warmup) if cfg.use_prototype else None

    def correct(self, logits: np.ndarray, x: np.ndarray) -> np.ndarray:
        out = np.asarray(logits, dtype=np.float64)
        if self.prior is not None:
            out = self.prior.correct(out)
        if self.proto is not None:
            out = self.proto.correct(out, x)
        return out

    def update(self, x: np.ndarray, probs: np.ndarray) -> None:
        if self.prior is not None:
            self.prior.update(probs)
        if self.proto is not None:
            self.proto.update(x, probs)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum()


def replay_adapted(
    logits_seq: list[np.ndarray],
    x_seq: list[np.ndarray],
    cfg: AdaptationConfig | None,
) -> np.ndarray:
    """Replay one patient's beat sequence causally; returns per-beat corrected probabilities.

    With cfg=None this is the unadapted baseline (plain softmax). The corrected decision
    for beat i is a function only of beats 0..i-1 state plus beat i's own input — this
    ordering is the causality contract exercised by the prefix-invariance test.
    """
    n = len(logits_seq)
    out = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    adapter = OnlinePatientAdapter(cfg) if cfg is not None else None
    for i in range(n):
        lg = np.asarray(logits_seq[i], dtype=np.float64)
        if adapter is not None:
            lg = adapter.correct(lg, x_seq[i])
        probs = softmax_np(lg)
        out[i] = probs
        if adapter is not None:
            adapter.update(np.asarray(x_seq[i], dtype=np.float64), probs)
    return out
