"""Unified ONNX Runtime & PyTorch inference engine with Multi-Scale TTA and Calibration."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess_pil(pil_img: Image.Image, img_size: int = 320, zoom: float = 1.0) -> np.ndarray:
    img = pil_img.convert("RGB")
    resize_short = int(img_size * 1.12 * zoom)
    w, h = img.size
    scale = resize_short / min(w, h)
    nw, nh = max(img_size, int(round(w * scale))), max(img_size, int(round(h * scale)))
    img = img.resize((nw, nh), Image.BILINEAR)
    left = (nw - img_size) // 2
    top = (nh - img_size) // 2
    img = img.crop((left, top, left + img_size, top + img_size))
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr[np.newaxis, ...]


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / max(temperature, 1e-6)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def normalized_entropy(probs: np.ndarray) -> float:
    n_classes = len(probs)
    p = np.clip(probs, 1e-8, 1.0)
    return float(-np.sum(p * np.log(p)) / np.log(n_classes))


class PaddyONNXPredictor:
    """Lightweight CPU/Edge predictor powered by ONNX Runtime."""

    def __init__(self, onnx_path: str | Path, class_names: list[str], img_size: int = 320, temperature: float = 0.753):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.class_names = class_names
        self.img_size = img_size
        self.temperature = temperature

    def predict(self, pil_img: Image.Image, use_multiscale_tta: bool = True) -> dict:
        x_base = preprocess_pil(pil_img, self.img_size, zoom=1.0)
        logits = self.session.run(None, {self.input_name: x_base})[0]

        if use_multiscale_tta:
            x_hflip = x_base[:, :, :, ::-1].copy()
            x_vflip = x_base[:, :, ::-1, :].copy()
            x_zoom = preprocess_pil(pil_img, self.img_size, zoom=1.22)
            l_h = self.session.run(None, {self.input_name: x_hflip})[0]
            l_v = self.session.run(None, {self.input_name: x_vflip})[0]
            l_z = self.session.run(None, {self.input_name: x_zoom})[0]
            logits = 0.40 * logits + 0.20 * l_h + 0.15 * l_v + 0.25 * l_z

        probs = softmax(logits[0], temperature=self.temperature)
        pred_id = int(np.argmax(probs))
        return {
            "label": self.class_names[pred_id],
            "confidence": float(probs[pred_id]),
            "entropy_norm": normalized_entropy(probs),
            "probs": {self.class_names[i]: float(probs[i]) for i in np.argsort(-probs)},
        }
