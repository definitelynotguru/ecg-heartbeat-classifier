"""1D Grad-CAM for visualizing waveform regions that drive ECGCNN1D predictions."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ecg_classifier.data.rr_features import DEFAULT_RR_FEATURES
from ecg_classifier.models.cnn1d import ECGCNN1D


def compute_gradcam_1d(
    model: ECGCNN1D,
    segment: np.ndarray,
    target_class: int | None = None,
    device: torch.device | str = "cpu",
    rr_features: np.ndarray | None = None,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Compute a normalized [0, 1] 1D Grad-CAM saliency map for a single beat segment.

    Returns (cam_1d, predicted_class_idx, probabilities).
    """
    model.eval()
    arr = np.asarray(segment, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D beat segment, got shape {arr.shape}.")

    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, L)
    rr_t: torch.Tensor | None = None
    if model.num_rr_features > 0:
        rr_arr = DEFAULT_RR_FEATURES if rr_features is None else np.asarray(rr_features, dtype=np.float32).reshape(-1)
        rr_t = torch.from_numpy(rr_arr).unsqueeze(0).to(device)
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = model.features[-1]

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
        cam_upsampled = F.interpolate(cam, size=arr.shape[0], mode="linear", align_corners=False)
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
