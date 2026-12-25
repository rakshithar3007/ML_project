"""Grad-CAM explainability implementation for EfficientNet-B0."""

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn


class EfficientNetGradCAM:
    """Gradient-weighted Class Activation Mapping targeting EfficientNet-B0's final conv layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.model.eval()
        self.target_layer = target_layer if target_layer is not None else model.features[-1]

        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._forward_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._backward_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()

    def _save_gradient(
        self,
        _module: nn.Module,
        _grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        """Release registered forward and backward hooks."""
        if self._forward_handle is not None:
            self._forward_handle.remove()
            self._forward_handle = None  # type: ignore[assignment]
        if self._backward_handle is not None:
            self._backward_handle.remove()
            self._backward_handle = None  # type: ignore[assignment]

    def __enter__(self) -> "EfficientNetGradCAM":
        return self

    def __exit__(self, *_args: object) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Compute normalized Grad-CAM heatmap in [0, 1] for a single input tensor (1, 3, H, W)."""
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError(f"Expected input tensor of shape (1, 3, H, W), got {tuple(input_tensor.shape)}.")

        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)

        pred_idx = int(probabilities.argmax(dim=1).item())
        cls_idx = pred_idx if target_class is None else int(target_class)
        confidence = float(probabilities[0, pred_idx].item())

        score = logits[0, cls_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        # Global average pool gradients over spatial dimensions (H', W')
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze(0).squeeze(0)

        cam_np = cam.cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np.astype(np.float32), pred_idx, confidence


def create_gradcam_visuals(
    original_rgb: Image.Image,
    cam_map: np.ndarray,
    alpha: float = 0.45,
) -> tuple[Image.Image, Image.Image]:
    """Resize normalized CAM to original image size and return (heatmap_pil, overlay_pil)."""
    orig_w, orig_h = original_rgb.size
    cam_resized = cv2.resize(cam_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    cam_uint8 = np.uint8(np.clip(cam_resized * 255.0, 0, 255))

    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    orig_np = np.array(original_rgb.convert("RGB"), dtype=np.uint8)
    overlay_np = cv2.addWeighted(orig_np, 1.0 - alpha, heatmap_rgb, alpha, 0)

    return Image.fromarray(heatmap_rgb), Image.fromarray(overlay_np)
