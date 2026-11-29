"""AAMI EC57 heartbeat annotation mapping and auditing utilities."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

CLASS_NAMES: tuple[str, ...] = ("N", "S", "V", "F")
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

CLASS_DESCRIPTIONS: dict[str, str] = {
    "N": "Non-ectopic (normal, bundle branch block, escape)",
    "S": "Supraventricular ectopic",
    "V": "Ventricular ectopic",
    "F": "Fusion of ventricular and normal",
}

AAMI_SYMBOL_TO_CLASS: dict[str, str] = {
    # Class N: Normal and non-ectopic beats
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    # Class S: Supraventricular ectopic beats
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    # Class V: Ventricular ectopic beats
    "V": "V",
    "E": "V",
    # Class F: Fusion beats
    "F": "F",
    # Class Q: Unknown / paced beats (audited, excluded from 4-class targets)
    "/": "Q",
    "f": "Q",
    "Q": "Q",
}

Q_SYMBOLS: frozenset[str] = frozenset({"/", "f", "Q"})


def map_symbol_to_aami(symbol: str) -> str | None:
    """Map a single MIT-BIH annotation symbol to its AAMI superclass (N, S, V, F, Q) or None for non-beat symbols."""
    return AAMI_SYMBOL_TO_CLASS.get(symbol)


def map_symbol_to_target(symbol: str) -> int | None:
    """Map a MIT-BIH annotation symbol to a 4-class integer label (0..3), or None if Q or non-beat."""
    aami = map_symbol_to_aami(symbol)
    if aami is None or aami == "Q":
        return None
    return CLASS_TO_IDX[aami]


def audit_annotation_symbols(symbols: Iterable[str]) -> dict[str, object]:
    """Count target classes, excluded Q symbols, and excluded non-beat symbols."""
    target_counts: Counter[str] = Counter({c: 0 for c in CLASS_NAMES})
    q_counts: Counter[str] = Counter()
    non_beat_counts: Counter[str] = Counter()
    total = 0

    for sym in symbols:
        total += 1
        aami = map_symbol_to_aami(sym)
        if aami in CLASS_TO_IDX:
            target_counts[aami] += 1
        elif aami == "Q":
            q_counts[sym] += 1
        else:
            non_beat_counts[sym] += 1

    return {
        "total_annotations": total,
        "target_counts": {c: int(target_counts[c]) for c in CLASS_NAMES},
        "total_target_beats": int(sum(target_counts.values())),
        "excluded_q_total": int(sum(q_counts.values())),
        "excluded_q_by_symbol": dict(sorted(q_counts.items())),
        "excluded_non_beat_total": int(sum(non_beat_counts.values())),
        "excluded_non_beat_by_symbol": dict(sorted(non_beat_counts.items())),
    }
