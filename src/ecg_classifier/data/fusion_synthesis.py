"""Wave 4.2: Physiology-based same-record N/V Fusion (F) beat synthesis (training-only)."""

from __future__ import annotations

import numpy as np

from ecg_classifier.data.dataset import BeatPartition


def _shift_edge(x: np.ndarray, shift: int) -> np.ndarray:
    """Shift a 1D beat waveform by `shift` samples with edge padding (no wraparound)."""
    if shift == 0:
        return x
    out = np.empty_like(x)
    if shift > 0:
        out[:shift] = x[0]
        out[shift:] = x[:-shift]
    else:
        s = -shift
        out[-s:] = x[-1]
        out[:-s] = x[s:]
    return out


def _zscore(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return ((x - float(x.mean())) / (float(x.std()) + eps)).astype(np.float32)


def synthesize_same_record_fusion(
    train_part: BeatPartition,
    target_count: int = 2000,
    alpha_range: tuple[float, float] = (0.25, 0.75),
    max_shift: int = 3,
    min_n_per_record: int = 5,
    min_v_per_record: int = 3,
    p_slice: tuple[int, int] = (20, 70),
    qrs_slice: tuple[int, int] = (70, 120),
    seed: int = 42,
) -> BeatPartition:
    """Synthesize physiological Fusion (F, label=3) beats by blending same-record N and V beats.

    Strictly operates within each individual training record so waveforms from two different
    patients are never mixed. Never call on validation or held-out test partitions.
    """
    if target_count <= 0:
        return train_part

    rng = np.random.default_rng(seed)
    unique_records = np.unique(train_part.record_ids)

    eligible: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for rid in unique_records:
        mask = train_part.record_ids == rid
        n_idx = np.flatnonzero(mask & (train_part.y == 0))
        v_idx = np.flatnonzero(mask & (train_part.y == 2))
        if len(n_idx) >= min_n_per_record and len(v_idx) >= min_v_per_record:
            sub_id = str(train_part.subject_ids[n_idx[0]])
            eligible.append((str(rid), sub_id, n_idx, v_idx))

    if not eligible:
        return train_part

    # Weight per-record quota by sqrt(min(|N|, |V|)) so no single record dominates synthetic F.
    weights = np.array([np.sqrt(min(len(n_i), len(v_i))) for _, _, n_i, v_i in eligible], dtype=np.float64)
    weights /= weights.sum()
    counts = np.maximum(1, np.round(weights * target_count).astype(np.int64))
    total_syn = int(counts.sum())

    win_len = train_part.X.shape[1]
    has_rr = train_part.rr_features is not None
    has_tmpl = train_part.template_residuals is not None and train_part.template_scalars is not None
    rr_dim = train_part.rr_features.shape[1] if has_rr and train_part.rr_features is not None else 6

    syn_X = np.empty((total_syn, win_len), dtype=np.float32)
    syn_y = np.full(total_syn, 3, dtype=np.int64)
    syn_rids = np.empty(total_syn, dtype=train_part.record_ids.dtype)
    syn_sids = np.empty(total_syn, dtype=train_part.subject_ids.dtype)
    syn_rpeaks = np.zeros(total_syn, dtype=np.int64)
    syn_syms = np.full(total_syn, "F_syn", dtype="<U8")
    syn_rr = np.empty((total_syn, rr_dim), dtype=np.float32) if has_rr else None
    syn_resid = np.empty((total_syn, win_len), dtype=np.float32) if has_tmpl else None
    syn_scalars = np.empty((total_syn, 3), dtype=np.float32) if has_tmpl else None

    p0, p1 = p_slice
    q0, q1 = qrs_slice
    cursor = 0

    for (rid, sub_id, n_idx, v_idx), count in zip(eligible, counts):
        chosen_n = rng.choice(n_idx, size=int(count), replace=True)
        chosen_v = rng.choice(v_idx, size=int(count), replace=True)
        alphas = rng.uniform(alpha_range[0], alpha_range[1], size=int(count)).astype(np.float32)
        shifts = rng.integers(-max_shift, max_shift + 1, size=int(count)) if max_shift > 0 else np.zeros(int(count), dtype=np.int64)

        for j in range(int(count)):
            i_n = int(chosen_n[j])
            i_v = int(chosen_v[j])
            alpha = float(alphas[j])
            shift = int(shifts[j])

            x_n = train_part.X[i_n]
            x_v = _shift_edge(train_part.X[i_v], shift)
            x_syn = _zscore((1.0 - alpha) * x_n + alpha * x_v)
            syn_X[cursor] = x_syn
            syn_rids[cursor] = rid
            syn_sids[cursor] = sub_id
            syn_rpeaks[cursor] = int(train_part.r_peaks[i_n])

            if syn_rr is not None and train_part.rr_features is not None:
                syn_rr[cursor] = (0.65 * train_part.rr_features[i_n] + 0.35 * train_part.rr_features[i_v]).astype(np.float32)

            if syn_resid is not None and syn_scalars is not None and train_part.template_residuals is not None:
                tmpl = x_n - train_part.template_residuals[i_n]
                resid = np.clip(x_syn - tmpl, -6.0, 6.0).astype(np.float32)
                syn_resid[cursor] = resid

                denom = float(np.linalg.norm(x_syn) * np.linalg.norm(tmpl))
                corr = float(np.dot(x_syn, tmpl) / denom) if denom > 1e-6 else 1.0
                corr = float(np.clip(corr, -1.0, 1.0))
                qrs_rms = float(np.sqrt(np.mean(resid[q0:q1] ** 2)))
                p_rms = float(np.sqrt(np.mean(resid[p0:p1] ** 2)))
                syn_scalars[cursor] = (corr, min(qrs_rms, 5.0), min(p_rms, 5.0))

            cursor += 1

    return BeatPartition(
        X=np.concatenate([train_part.X, syn_X], axis=0),
        y=np.concatenate([train_part.y, syn_y], axis=0),
        record_ids=np.concatenate([train_part.record_ids, syn_rids], axis=0),
        subject_ids=np.concatenate([train_part.subject_ids, syn_sids], axis=0),
        r_peaks=np.concatenate([train_part.r_peaks, syn_rpeaks], axis=0),
        raw_symbols=np.concatenate([train_part.raw_symbols.astype("<U8"), syn_syms], axis=0),
        rr_features=np.concatenate([train_part.rr_features, syn_rr], axis=0) if syn_rr is not None and train_part.rr_features is not None else None,
        template_residuals=np.concatenate([train_part.template_residuals, syn_resid], axis=0)
        if syn_resid is not None and train_part.template_residuals is not None
        else None,
        template_scalars=np.concatenate([train_part.template_scalars, syn_scalars], axis=0)
        if syn_scalars is not None and train_part.template_scalars is not None
        else None,
    )
