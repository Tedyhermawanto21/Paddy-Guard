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
        return {}, "Silakan unggah foto daun padi terlebih dahulu."
    if predictor is None:
        return {}, (
            f"Model ONNX belum ditemukan di `{MODEL_ONNX_PATH}`.\n\n"
            "Jalankan notebook `notebooks/PaddyGuard_AI_v2_MultiDomain_320px.ipynb` di Google Colab "
            "untuk mengekspor file `.onnx`, lalu simpan ke folder `models/` atau atur env `PADDYGUARD_ONNX_PATH`."
        )

    res = predictor.predict(pil_img, use_multiscale_tta=use_multiscale_tta)
    pred_label = res["label"]
    conf = res["confidence"]
    ent = res["entropy_norm"]
    info = get_treatment_info(pred_label)

    warn = ""
    if conf < CONF_THRESH or ent > ENTROPY_THRESH:
        warn = (
            f"> **PERINGATAN KETIDAKPASTIAN / OOD** (Confidence: `{conf*100:.1f}%`, Entropi: `{ent:.2f}`): "
            "Gambar mungkin kurang fokus, non-kamera/ilustrasi, bukan daun padi, atau menunjukkan gejala campuran. "
            "Disarankan foto ulang lebih tajam atau verifikasi dengan PPL.\n\n"
        )

    steps_md = "\n".join([f"- {s}" for s in info["penanganan"]])
    report_md = (
        f"{warn}### Hasil Diagnosis (v2 Calibrated): **{info['nama_id']}** (`{pred_label}`)\n"
        f"- **Keyakinan AI (T={TEMPERATURE:.2f}):** `{conf*100:.2f}%` | **Entropi OOD:** `{ent:.2f}` | **Risiko:** **{info['tingkat_risiko']}**\n"
        f"- **Penyebab:** {info['kategori']}\n"
        f"- **Gejala:** {info['gejala']}\n\n"
        f"### Rekomendasi Penanganan Awal\n{steps_md}"
    )
    top5 = dict(list(res["probs"].items())[:5])
    return top5, report_md


demo = gr.Interface(
    fn=diagnose,
    inputs=[
        gr.Image(type="pil", label="Unggah Foto Daun Padi (Canopy atau Close-Up Kamera HP)"),
        gr.Checkbox(value=True, label="Aktifkan Multi-Scale TTA (Full + Center Zoom + Flip)"),
    ],
    outputs=[
        gr.Label(num_top_classes=3, label="Top-3 Probabilitas Terkalibrasi"),
        gr.Markdown(label="Laporan Agronomi & Dual Safety Guard"),
    ],
    title="PaddyGuard AI v2 — Deteksi Dini Penyakit Tanaman Padi",
    description=(
        "ConvNeXt-Small-384 @320px Multi-Domain (18.253 foto lapangan, 10 kelas) + "
        "Temperature Scaling + Dual Safety Guard + Panduan Agronomi Bahasa Indonesia."
    ),
)

if __name__ == "__main__":
    demo.launch()
