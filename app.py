"""Standalone Gradio Web Application for PaddyGuard AI v2 (Hugging Face Spaces / Local)."""

import json
import os
from pathlib import Path
import gradio as gr
from PIL import Image

from src.knowledge_base import CLASS_NAMES, get_treatment_info
from src.inference import PaddyONNXPredictor

CONFIG_PATH = Path("configs/class_names.json")
CFG = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else {}

MODEL_ONNX_PATH = os.environ.get("PADDYGUARD_ONNX_PATH", "models/paddy_v2_convnext_small_prod_320_fp32.onnx")
IMG_SIZE = int(CFG.get("img_size", 320))
TEMPERATURE = float(CFG.get("calibration_temperature", 0.753))
CONF_THRESH = float(CFG.get("confidence_threshold", 0.70))
ENTROPY_THRESH = float(CFG.get("entropy_threshold", 0.45))

predictor = None
if Path(MODEL_ONNX_PATH).exists():
    predictor = PaddyONNXPredictor(
        onnx_path=MODEL_ONNX_PATH,
        class_names=CLASS_NAMES,
        img_size=IMG_SIZE,
        temperature=TEMPERATURE,
    )


def diagnose(pil_img: Image.Image | None, use_multiscale_tta: bool = True):
    if pil_img is None:
        return {}, "Please upload a rice leaf photo to run diagnosis."
    if predictor is None:
        return {}, (
            f"ONNX model not found at `{MODEL_ONNX_PATH}`.\n\n"
            "Run `notebooks/PaddyGuard_AI_v2_MultiDomain_320px.ipynb` on Google Colab to export the `.onnx` model, "
            "place it under `models/`, or set the `PADDYGUARD_ONNX_PATH` environment variable."
        )

    res = predictor.predict(pil_img, use_multiscale_tta=use_multiscale_tta)
    pred_label = res["label"]
    conf = res["confidence"]
    ent = res["entropy_norm"]
    info = get_treatment_info(pred_label)

    warn = ""
    if conf < CONF_THRESH or ent > ENTROPY_THRESH:
        warn = (
            f"> **UNCERTAINTY / OOD WARNING** (Confidence: `{conf*100:.1f}%`, Entropy: `{ent:.2f}`): "
            "The image may be out of focus, non-photographic/illustrated, not a rice leaf, or show mixed symptoms. "
            "Please retake a sharp close-up smartphone photo or consult an agricultural extension officer.\n\n"
        )

    steps_md = "\n".join([f"- {s}" for s in info["actions"]])
    report_md = (
        f"{warn}### Diagnosis (v2 Calibrated): **{info['display_name']}** (`{pred_label}`)\n"
        f"- **Calibrated Confidence (T={TEMPERATURE:.2f}):** `{conf*100:.2f}%` | "
        f"**OOD Entropy:** `{ent:.2f}` | **Risk Level:** **{info['risk_level']}**\n"
        f"- **Cause / Pathogen:** {info['category']}\n"
        f"- **Key Symptoms:** {info['symptoms']}\n\n"
        f"### Recommended Early Management\n{steps_md}"
    )
    top5 = dict(list(res["probs"].items())[:5])
    return top5, report_md


demo = gr.Interface(
    fn=diagnose,
    inputs=[
        gr.Image(type="pil", label="Upload Rice Leaf Photo (Canopy or Close-Up Smartphone Image)"),
        gr.Checkbox(value=True, label="Enable Multi-Scale TTA (Full + Center Zoom + Flip)"),
    ],
    outputs=[
        gr.Label(num_top_classes=3, label="Top-3 Calibrated Probabilities"),
        gr.Markdown(label="Agronomic Report & Dual Safety Guard"),
    ],
    title="PaddyGuard AI v2 — Multi-Domain Rice Leaf Disease Detection",
    description=(
        "ConvNeXt-Small-384 @320px trained on 18,253 multi-domain field images (10 classes) with "
        "Temperature Scaling calibration, Dual OOD Safety Guard, and actionable agronomic recommendations."
    ),
)

if __name__ == "__main__":
    demo.launch()
