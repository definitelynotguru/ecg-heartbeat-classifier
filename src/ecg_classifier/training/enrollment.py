"""Wave 5.2: Strictly separated 5-minute labeled patient enrollment mode (zero temporal leakage)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ecg_classifier.data.dataset import BeatPartition


def split_record_enrollment_indices(
    r_peaks: np.ndarray,
    record_ids: np.ndarray,
    enrollment_seconds: float = 300.0,
    fs: float = 360.0,
    min_enroll_beats: int = 20,
    min_eval_beats: int = 20,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Split each record into strictly disjoint enrollment (<= enrollment_seconds) and eval (> enrollment_seconds) indices."""
    cutoff_samples = int(round(enrollment_seconds * fs))
    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for rec in np.unique(record_ids):
        rec_idx = np.where(record_ids == rec)[0]
        rec_peaks = r_peaks[rec_idx]
        t0 = int(rec_peaks.min())
        enroll_mask = (rec_peaks - t0) <= cutoff_samples
        enroll_idx = rec_idx[enroll_mask]
        eval_idx = rec_idx[~enroll_mask]
        if len(enroll_idx) >= min_enroll_beats and len(eval_idx) >= min_eval_beats:
            splits[str(rec)] = (enroll_idx, eval_idx)
    return splits


def enroll_and_predict_partition(
    base_model: nn.Module,
    part: BeatPartition,
    enrollment_seconds: float = 300.0,
    fs: float = 360.0,
    steps: int = 25,
    lr: float = 2e-3,
    anchor_l2: float = 5e-2,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate cold-start vs 5-minute labeled patient enrollment on identical post-enrollment windows.

    For each record:
      1. Cold-start predicts on eval_idx (> enrollment_seconds) using frozen base_model.
      2. Enrolled mode clones base_model (isolated per record), fine-tunes ONLY the classifier head
         on enroll_idx (<= enrollment_seconds) with L2-SP anchoring toward the pretrained head weights,
         then predicts on the exact same eval_idx.
    """
    splits = split_record_enrollment_indices(
        part.r_peaks, part.record_ids, enrollment_seconds=enrollment_seconds, fs=fs
    )
    wf_all = part.waveform_tensor_array(use_template_channel=True)
    aux_all = part.aux_feature_array(use_template_scalars=True)
    dev = torch.device(device)

    eval_indices_all: list[np.ndarray] = []
    cold_probs_list: list[np.ndarray] = []
    enr_probs_list: list[np.ndarray] = []

    base_model = base_model.to(dev)
    base_model.eval()
    loss_fn = nn.CrossEntropyLoss()

    for rec, (enroll_idx, eval_idx) in splits.items():
        # 1. Cold-start predictions on eval_idx
        with torch.inference_mode():
            bx = torch.from_numpy(wf_all[eval_idx]).to(dev)
            ba = torch.from_numpy(aux_all[eval_idx]).to(dev)
            cold_probs = torch.softmax(base_model(bx, ba), dim=1).cpu().numpy()

        # 2. Isolated per-record 5-minute enrollment (head-only fine-tuning with L2-SP anchor)
        patient_model = copy.deepcopy(base_model).to(dev)
        patient_model.eval()  # Keep BatchNorm running stats frozen to prevent small-window BN drift
        for p in patient_model.parameters():
            p.requires_grad = False
        head_params = [p for p in patient_model.classifier.parameters()]
        for p in head_params:
            p.requires_grad = True
        anchor_weights = [p.detach().clone() for p in head_params]

        ex = torch.from_numpy(wf_all[enroll_idx]).to(dev)
        ea = torch.from_numpy(aux_all[enroll_idx]).to(dev)
        ey = torch.from_numpy(part.y[enroll_idx].astype(np.int64)).to(dev)

        # Precompute frozen backbone embeddings once -> ~10x faster enrollment!
        with torch.no_grad():
            emb = patient_model.extract_embedding(ex, ea).detach()

        opt = torch.optim.AdamW(head_params, lr=lr, weight_decay=0.0)
        for _ in range(steps):
            opt.zero_grad()
            logits = patient_model.classifier(emb)
            ce = loss_fn(logits, ey)
            l2_anchor = sum(torch.sum((p - w0) ** 2) for p, w0 in zip(head_params, anchor_weights))
            loss = ce + anchor_l2 * l2_anchor
            loss.backward()
            opt.step()

        with torch.inference_mode():
            enr_probs = torch.softmax(patient_model(bx, ba), dim=1).cpu().numpy()

        eval_indices_all.append(eval_idx)
        cold_probs_list.append(cold_probs)
        enr_probs_list.append(enr_probs)

    cat_idx = np.concatenate(eval_indices_all, axis=0)
    return {
        "eval_indices": cat_idx,
        "y_true": part.y[cat_idx].astype(np.int64),
        "r_peaks": part.r_peaks[cat_idx].astype(np.int64),
        "record_ids": part.record_ids[cat_idx],
        "subject_ids": part.subject_ids[cat_idx],
        "cold_probs": np.concatenate(cold_probs_list, axis=0),
        "enrolled_probs": np.concatenate(enr_probs_list, axis=0),
        "num_enrolled_records": len(splits),
    }
