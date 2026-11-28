"""Dependency-free PyTorch Grad-CAM implementation for ConvNeXt and CNN backbones."""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


class SimpleGradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module, device: torch.device, img_size: int = 320):
        self.model = model
        self.device = device
        self.img_size = img_size
        self.activations = None
        self.gradients = None
        self.h1 = target_layer.register_forward_hook(self._save_act)
        self.h2 = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _module, _inp, output):
        self.activations = output.detach()

    def _save_grad(self, _module, _grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None, temperature: float = 1.0):
        self.model.eval()
        self.model.zero_grad()
        x = input_tensor.to(self.device).requires_grad_(True)
        logits = self.model(x)
        probs = F.softmax(logits / temperature, dim=1)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        logits[:, class_idx].sum().backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, float(probs[0, class_idx].item()), probs[0].detach().cpu().numpy()

    def close(self):
        self.h1.remove()
        self.h2.remove()


def overlay_gradcam(pil_img: Image.Image, cam: np.ndarray, img_size: int = 320, alpha: float = 0.45) -> Image.Image:
    base_np = np.array(pil_img.convert("RGB").resize((img_size, img_size)), dtype=np.float32) / 255.0
    heatmap = plt.get_cmap("jet")(cam)[:, :, :3]
    blended = np.clip((1.0 - alpha) * base_np + alpha * heatmap, 0.0, 1.0)
    return Image.fromarray((blended * 255).astype(np.uint8))
