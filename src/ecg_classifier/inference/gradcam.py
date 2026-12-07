"""1D Grad-CAM for visualizing waveform regions that drive ECGCNN1D predictions."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ecg_classifier.data.rr_features import DEFAULT_RR_FEATURES
from ecg_classifier.data.template_features import DEFAULT_TEMPLATE_SCALARS
from ecg_classifier.models.cnn1d import ECGCNN1D


def compute_gradcam_1d(
    model: ECGCNN1D,
    segment: np.ndarray,
    target_class: int | None = None,
    device: torch.device | str = "cpu",
    rr_features: np.ndarray | None = None,
    template_residual: np.ndarray | None = None,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Compute a normalized [0, 1] 1D Grad-CAM saliency map for a single beat segment.

    Returns (cam_1d, predicted_class_idx, probabilities).
    """
    model.eval()
    arr = np.asarray(segment, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == model.in_channels:
        x_np = arr
        win_len = int(arr.shape[1])
    elif arr.ndim == 1:
        win_len = int(arr.shape[0])
        if model.in_channels == 2:
            res = np.zeros_like(arr) if template_residual is None else np.asarray(template_residual, dtype=np.float32).reshape(-1)
            x_np = np.stack([arr, res], axis=0)
        else:
            x_np = arr[None, :]
    else:
        raise ValueError(f"Expected 1D beat segment or (C, L) array, got shape {arr.shape}.")

    x = torch.from_numpy(x_np).unsqueeze(0).to(device)
    rr_t: torch.Tensor | None = None
    if model.num_rr_features > 0:
        if rr_features is None:
            if model.num_rr_features == DEFAULT_RR_FEATURES.shape[0] + DEFAULT_TEMPLATE_SCALARS.shape[0]:
                rr_arr = np.concatenate([DEFAULT_RR_FEATURES, DEFAULT_TEMPLATE_SCALARS], axis=0)
            else:
                rr_arr = DEFAULT_RR_FEATURES
        else:
            rr_arr = np.asarray(rr_features, dtype=np.float32).reshape(-1)
            if rr_arr.shape[0] == DEFAULT_RR_FEATURES.shape[0] and model.num_rr_features == DEFAULT_RR_FEATURES.shape[0] + DEFAULT_TEMPLATE_SCALARS.shape[0]:
                rr_arr = np.concatenate([rr_arr, DEFAULT_TEMPLATE_SCALARS], axis=0)
        rr_t = torch.from_numpy(rr_arr).unsqueeze(0).to(device)
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    if hasattr(model, "features"):
        target_layer = model.features[-1]
    elif hasattr(model, "stages"):
        # SphygmosNet: final residual block of the last stage (highest-level spatial map)
        target_layer = model.stages[-1][-1]
    else:
        raise ValueError(f"no Grad-CAM target layer known for {type(model).__name__}")

    def fwd_hook(_module: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out)

    def bwd_hook(_module: torch.nn.Module, _grad_in: tuple[torch.Tensor, ...], grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0])

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x, rr_t) if rr_t is not None else model(x)
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        cls_idx = pred_idx if target_class is None else int(target_class)

        score = logits[0, cls_idx]
        score.backward()

        act = activations[0].detach()  # (1, C, T)
        grad = gradients[0].detach()  # (1, C, T)
        weights = grad.mean(dim=2, keepdim=True)  # (1, C, 1)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # (1, 1, T)
        cam_upsampled = F.interpolate(cam, size=win_len, mode="linear", align_corners=False)
        cam_np = cam_upsampled.squeeze().cpu().numpy().astype(np.float32)

        max_val = float(cam_np.max())
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        else:
            cam_np = np.zeros_like(cam_np)
    finally:
        h_fwd.remove()
        h_bwd.remove()

    return cam_np, pred_idx, probs
