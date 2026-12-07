"""Wave 6.5: Episode-based alarm evaluation.

Beat-level FP/hour overestimates clinical alarm burden because alarms are episode-driven:
a run of consecutive ectopic beats is ONE event, not N independent alarms. Clinical
definitions (e.g. non-sustained VT = 3+ consecutive ventricular beats) group beats into
episodes; what matters is whether each true episode raises an alarm and how many alarm
episodes fire where nothing is happening.

Method:
  - Episodes = maximal runs of consecutive beats of the target class within one record,
    with a minimum run length (default 3, the clinical NSVT threshold).
  - A predicted episode is a true detection if it temporally overlaps any true episode
    (one-to-many overlap collapses to a single detection — re-alarming inside an episode
    is not double-counted).
  - Predicted episodes overlapping no true episode are false episode alarms.
  - True episodes with no overlapping predicted episode are missed episodes.

Everything operates on beat sequences within a record in time order; no future information
is used anywhere downstream — this is an evaluation grouping, applied after classification.
"""

from __future__ import annotations

from typing import Any

import numpy as np

AAMI_INDEX: dict[str, int] = {"N": 0, "S": 1, "V": 2, "F": 3}


def extract_episodes(
    labels: np.ndarray,
    r_peaks: np.ndarray,
    target_idx: int,
    min_run: int = 3,
) -> list[tuple[int, int]]:
    """Maximal runs of consecutive `target_idx` labels with length >= min_run.

    Returns episode spans as (start_peak, end_peak) sample-index tuples (inclusive).
    `labels` and `r_peaks` must be the beat sequence of a single record in time order.
    """
    lab = np.asarray(labels, dtype=np.int64)
    peaks = np.asarray(r_peaks, dtype=np.int64)
    episodes: list[tuple[int, int]] = []
    run_start = -1
    for i in range(len(lab)):
        if lab[i] == target_idx:
            if run_start < 0:
                run_start = i
        else:
            if run_start >= 0 and (i - run_start) >= min_run:
                episodes.append((int(peaks[run_start]), int(peaks[i - 1])))
            run_start = -1
    if run_start >= 0 and (len(lab) - run_start) >= min_run:
        episodes.append((int(peaks[run_start]), int(peaks[-1])))
    return episodes


def episodes_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def compute_episode_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    r_peaks: np.ndarray,
    record_ids: np.ndarray,
    fs: float = 360.0,
    min_run: int = 3,
    classes: tuple[str, ...] = ("S", "V"),
) -> dict[str, Any]:
    """Episode-level alarm metrics per target class, pooled across records.

    Returns per class: episode sensitivity, missed/false episode counts, false episode
    alarms per hour, plus the number of true episodes.
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    peaks = np.asarray(r_peaks, dtype=np.int64)
    recs = np.asarray(record_ids)

    out: dict[str, Any] = {"min_run": int(min_run), "classes": {}}
    unique_recs = np.unique(recs)

    for cls in classes:
        idx = AAMI_INDEX[cls]
        total_true = 0
        detected = 0
        false_episodes = 0
        total_hours = 0.0

        for rec in unique_recs:
            mask = recs == rec
            rp = peaks[mask]
            order = np.argsort(rp)
            yt = y_t[mask][order]
            yp = y_p[mask][order]
            rps = rp[order]
            span_sec = float(max(int(rps.max()) - int(rps.min()), 1)) / float(fs) if len(rps) > 1 else 1.0
            total_hours += span_sec / 3600.0

            true_eps = extract_episodes(yt, rps, idx, min_run)
            pred_eps = extract_episodes(yp, rps, idx, min_run)
            total_true += len(true_eps)

            true_hit = [False] * len(true_eps)
            for pe in pred_eps:
                hit_any = False
                for ti, te in enumerate(true_eps):
                    if episodes_overlap(pe, te):
                        true_hit[ti] = True
                        hit_any = True
                if not hit_any:
                    false_episodes += 1
            detected += sum(true_hit)

        total_hours = max(total_hours, 1e-6)
        out["classes"][cls] = {
            "true_episodes": int(total_true),
            "detected_episodes": int(detected),
            "missed_episodes": int(total_true - detected),
            "episode_sensitivity": float(detected / max(total_true, 1)),
            "false_episode_alarms": int(false_episodes),
            "false_episode_alarms_per_hour": float(false_episodes / total_hours),
            "total_hours": float(total_hours),
        }
    return out


def compute_episode_metrics_async(
    y_true: np.ndarray,
    peaks_true: np.ndarray,
    y_pred: np.ndarray,
    peaks_pred: np.ndarray,
    record_ids_true: np.ndarray,
    record_ids_pred: np.ndarray,
    fs: float = 360.0,
    min_run: int = 3,
    classes: tuple[str, ...] = ("S", "V"),
) -> dict[str, Any]:
    """Episode metrics when truth and predictions are DIFFERENT beat sequences sharing the
    same time axis (e.g. reference annotations vs end-to-end detector output). Episodes are
    extracted per record per sequence and matched by temporal overlap.
    """
    yt_all = np.asarray(y_true, dtype=np.int64)
    pt_all = np.asarray(peaks_true, dtype=np.int64)
    yp_all = np.asarray(y_pred, dtype=np.int64)
    pp_all = np.asarray(peaks_pred, dtype=np.int64)
    rt = np.asarray(record_ids_true)
    rp_ = np.asarray(record_ids_pred)

    out: dict[str, Any] = {"min_run": int(min_run), "classes": {}}
    unique_recs = np.unique(np.concatenate([rt, rp_]))

    for cls in classes:
        idx = AAMI_INDEX[cls]
        total_true = 0
        detected = 0
        false_episodes = 0
        total_hours = 0.0

        for rec in unique_recs:
            mt = rt == rec
            mp = rp_ == rec
            rp_t = pt_all[mt]
            order = np.argsort(rp_t)
            true_eps = extract_episodes(yt_all[mt][order], rp_t[order], idx, min_run)

            rp_p = pp_all[mp]
            orderp = np.argsort(rp_p)
            pred_eps = extract_episodes(yp_all[mp][orderp], rp_p[orderp], idx, min_run)

            span_end = max(int(rp_t.max()) if len(rp_t) else 0, int(rp_p.max()) if len(rp_p) else 0)
            span_start = min(int(rp_t.min()) if len(rp_t) else 0, int(rp_p.min()) if len(rp_p) else 0)
            span_sec = max(span_end - span_start, 1) / float(fs)
            total_hours += span_sec / 3600.0

            total_true += len(true_eps)
            true_hit = [False] * len(true_eps)
            for pe in pred_eps:
                hit_any = False
                for ti, te in enumerate(true_eps):
                    if episodes_overlap(pe, te):
                        true_hit[ti] = True
                        hit_any = True
                if not hit_any:
                    false_episodes += 1
            detected += sum(true_hit)

        total_hours = max(total_hours, 1e-6)
        out["classes"][cls] = {
            "true_episodes": int(total_true),
            "detected_episodes": int(detected),
            "missed_episodes": int(total_true - detected),
            "episode_sensitivity": float(detected / max(total_true, 1)),
            "false_episode_alarms": int(false_episodes),
            "false_episode_alarms_per_hour": float(false_episodes / total_hours),
            "total_hours": float(total_hours),
        }
    return out
