# 🌾 PaddyGuard AI — Early Rice Crop Disease Detection (End-to-End Computer Vision)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-FP32%20%26%20INT8-005CED)](https://onnxruntime.ai/)
[![Gradio](https://img.shields.io/badge/Demo-Gradio-FF7C00)](https://www.gradio.app/)
[![Open In Colab (Drive)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/18yqQnZArqRLigp9Ch48DG_snJv5KzvCa)
[![Open In Colab (GitHub Mirror)](https://img.shields.io/badge/Colab-GitHub%20Mirror-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Tedyhermawanto21/Paddy-Guard/blob/main/notebooks/PaddyGuard_AI_v2_MultiDomain_320px.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Multi-Domain Computer Vision (`320×320`)** system for early detection of **10 rice crop conditions** (9 major diseases/pests + healthy), built with **Explainable AI (Grad-CAM)**, **Post-Hoc Probability Calibration (Temperature Scaling)**, a **Dual OOD Uncertainty Guard**, **ONNX Edge Optimization (FP32 & INT8)**, and an **interactive Gradio diagnostic assistant**.

---

## 1. Real-World Problem Statement
Rice is the primary staple food across Indonesia and Southeast Asia. Smallholder farmers frequently diagnose leaf diseases too late or **misapply pesticides** — for example, spraying **fungicides** against **bacterial infections** (*Bacterial Leaf Blight*) or **viral diseases** (*Tungro*, which has no chemical cure and requires Green Leafhopper vector control and roguing). Misdiagnosis drives yield loss, wasted input costs, and environmental harm.

**PaddyGuard AI** is engineered as a practical smartphone screening assistant focused on real-world reliability:
- **Impact-Aligned Metrics:** Prioritizes **Macro-F1** and **Per-Class Recall** under severe class imbalance, because *False Negatives* on fast-spreading diseases are far costlier than *False Positives*.
- **Visual Explainability:** Generates **Grad-CAM** heatmaps so farmers and agronomists can verify the network attends to **actual leaf lesions** rather than soil/sky backgrounds or color shortcuts.
- **Safe Decision Support:** Combines **Temperature Scaling** with a **Dual Safety Guard** (*Confidence* + *Normalized Shannon Entropy*) to flag blurry, low-quality, or out-of-distribution (OOD) inputs instead of returning overconfident wrong advice.

---

## 2. Real Engineering Iteration: `v1` → OOD Grad-CAM Failure Audit → `v2`

Rather than stopping at high accuracy on a single benchmark, this project documents a real-world failure audit and architectural upgrade:

1. **PaddyGuard v1 (`ConvNeXt-Tiny @224px`, Single-Domain *Paddy Doctor* — 10,407 images):**
   - Achieved **95.90% Test Accuracy** and **95.19% Macro-F1** on the *Paddy Doctor* holdout test set.
   - **OOD Failure Audit:** When tested on an external macro close-up **Brown Spot (`brown_spot`)** image from a regional Indonesian agriculture agency article, v1 misclassified it as **`tungro` (79.97% confidence)**.
   - **Root Causes Diagnosed via Grad-CAM:**
     - **Color Shortcut Bias:** Grad-CAM revealed the model focused on bright yellowing leaf edges (strongly correlated with `tungro` in *Paddy Doctor*) instead of the small dark brown sesame-seed lesions.
     - **Scale Shift:** *Paddy Doctor* mostly consists of medium-distance canopy photos, whereas the external test image was a tight macro close-up.
     - **Resolution Loss:** Downsampling to `224×224` washed out fine-grained `brown_spot` lesion detail.

2. **PaddyGuard v2 (`ConvNeXt-Small-384 @320px` + `MobileNetV3-Large @320px`, Multi-Domain — 18,253 images):**
   - **3-Source Multi-Domain Harmonization (Canopy + Close-Up)** with **Domain+Class Stratified Splitting** (`75% / 12.5% / 12.5%`).
   - **Higher Input Resolution (`320×320`)** (2× more pixels than v1) paired with an ImageNet-22k `384px`-pretrained `ConvNeXt-Small` backbone.
   - **Anti-Color-Shortcut Augmentation:** Multi-scale cropping `(0.45–1.0)`, stronger `ColorJitter`, **`RandomGrayscale(p=0.10)`**, `RandomAutocontrast`, and `RandomAdjustSharpness` to force lesion-texture learning over color shortcuts.
   - **Model EMA (`decay=0.9985`) + Multi-Scale TTA** (Full + Center Zoom `1.22×` + Horizontal/Vertical Flips).
   - **Post-Hoc Temperature Scaling (`T = 0.753`):** Reduced Holdout Test **Expected Calibration Error (ECE)** by **5.4×** (`0.0392` → **`0.0072`**).

---

## 3. Multi-Domain Dataset (18,253 Real Field Images, 10 Classes)

| Dataset Source (Hugging Face AgML) | Framing / Scale | Images | Class Coverage |
|---|---|---:|---|
| [`Project-AgML/paddy_disease_classification`](https://huggingface.co/datasets/Project-AgML/paddy_disease_classification) (*Paddy Doctor*) | Medium-Distance Canopy | 10,407 | All 10 canonical classes |
| [`Project-AgML/rice_leaf_disease_classification_india`](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_india) | Close-Up Leaf | 5,932 | `bacterial_leaf_blight`, `blast`, `brown_spot`, `tungro` |
| [`Project-AgML/rice_leaf_disease_classification_2`](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_2) | Natural Field Close-Up | 1,914 | `bacterial_leaf_blight`, `brown_spot`, `blast` |
| **Combined Multi-Domain Split (75% / 12.5% / 12.5%)** | **Canopy + Close-Up** | **18,253** | **Train: 13,689 \| Val: 2,282 \| Test: 2,282** |

![Multi-Domain Class Distribution](assets/01_eda_multidomain_distribution.png)

![Canopy vs Close-Up Domain Comparison](assets/02_eda_canopy_vs_closeup.png)

---

## 4. Experimental Results & Cross-Domain Evaluation (NVIDIA L4 GPU)

### 4.1 Model Comparison (`v1` vs `v2`, Edge vs Production)

| Version & Architecture | Dataset & Resolution | Params | Test Acc | Macro-F1 | TTA Macro-F1 |
|---|---|---:|---:|---:|---:|
| v1 `MobileNetV3-Large` (Edge) | 10.4k Canopy (`224px`) | 4.21 M | 94.49% | 94.02% | 94.42% |
| v1 `ConvNeXt-Tiny` (Prod) | 10.4k Canopy (`224px`) | 27.83 M | 95.90% | 95.19% | 95.15% |
| **v2 `MobileNetV3-Large` (Edge + EMA)** | **18.3k 3-Domain (`320px`)** | **4.21 M** | **96.23%** | **94.74%** | **94.59%** |
| **v2 `ConvNeXt-Small-384` (Prod + EMA)** | **18.3k 3-Domain (`320px`)** | **49.46 M** | **97.02%** | **95.86%** | **95.78%** |

- **Probability Calibration (*Temperature Scaling*, `T = 0.753`):**
  - Validation ECE: `0.0434` → **`0.0083`** (**5.2× reduction**)
  - Holdout Test ECE: `0.0392` → **`0.0072`** (**5.4× reduction**)

![v2 Training Curves](assets/03_v2_training_curves.png)

### 4.2 Cross-Domain Holdout Test Evaluation (2,282 Images)

| Test Domain | Samples | Classes | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| `agml_field_closeup` | 238 | 3 | **100.00%** | **100.00%** |
| `agml_india_closeup` | 741 | 4 | **100.00%** | **100.00%** |
| `paddy_doctor_canopy` | 1,303 | 10 | **94.55%** | **93.93%** |
| **ALL COMBINED (Multi-Domain)** | **2,282** | **10** | **96.89%** | **95.78%** |

### 4.3 Per-Class Classification Report (`ConvNeXt-Small v2 + Multi-Scale TTA`)

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `dead_heart` | 1.0000 | 0.9945 | **0.9972** | 181 |
| `brown_spot` | 0.9924 | 0.9800 | **0.9862** | 401 |
| `bacterial_leaf_blight` | 0.9909 | 0.9733 | **0.9820** | 337 |
| `bacterial_leaf_streak` | 0.9792 | 0.9792 | **0.9792** | 48 |
| `tungro` | 0.9797 | 0.9699 | **0.9748** | 299 |
| `blast` | 0.9727 | 0.9706 | **0.9717** | 477 |
| `normal` | 0.9589 | 0.9502 | **0.9545** | 221 |
| `bacterial_panicle_blight` | 0.9524 | 0.9524 | **0.9524** | 42 |
| `hispa` | 0.9272 | 0.9598 | **0.9432** | 199 |
| `downy_mildew` | 0.7841 | 0.8961 | **0.8364** | 77 |
| **Macro Average** | **0.9538** | **0.9626** | **0.9578** | **2,282** |

![Normalized Confusion Matrix](assets/04_v2_confusion_matrix.png)

---

## 5. Error Analysis, Robustness Stress-Test, & Explainable AI (Grad-CAM)

### 5.1 Hard-Case Error Analysis (71 Errors / 2,282 Test Samples — 3.11%)
Auditing the top-9 highest-confidence errors reveals that remaining mistakes concentrate in **`downy_mildew`** (precision `78.41%`) on medium-distance canopy photos where early mild chlorosis visually overlaps with `normal` or `hispa`.

![Top-9 Hard-Case Error Analysis](assets/05_v2_error_analysis_hard_cases.png)

### 5.2 Field & OOD Robustness Stress-Test (500 Degraded Test Samples)

| Stress-Test Scenario | Accuracy | Macro-F1 | Macro-F1 Drop |
|---|---:|---:|---:|
| Clean Multi-Domain Baseline | 96.40% | **93.97%** | — |
| Low Light / Overcast (`0.45×` brightness) | 95.80% | **93.45%** | `-0.52%` |
| **Extreme Yellow Saturation (`1.8×` color — Anti-Shortcut Test)** | **95.60%** | **93.41%** | **`-0.56%`** |
| Smartphone Motion/Focus Blur (`GaussianBlur r=2.2`) | 94.80% | **92.86%** | `-1.11%` |
| Harsh Sunlight / Overexposure (`1.65×` brightness) | 94.20% | **92.34%** | `-1.63%` |
| Painterly / Smooth Filter (Illustration Simulation) | 94.80% | **91.66%** | `-2.31%` |

![Field & OOD Robustness Stress-Test](assets/06_v2_field_stress_test.png)

### 5.3 Explainable AI — Grad-CAM Across Canopy & Close-Up Domains
Grad-CAM confirms that `ConvNeXt-Small v2` attends directly to diseased leaf lesions across both close-up and canopy framing.

![Grad-CAM Explainability](assets/07_v2_gradcam_explainability.png)

---

## 6. Edge Deployment Optimization (ONNX FP32 vs Dynamic INT8)

| Model (`320×320`) | ONNX FP32 | ONNX INT8 | Compression | Max Logit Diff vs PyTorch | CPU FP32 | CPU INT8 |
|---|---:|---:|---:|---:|---:|---:|
| **`paddy_v2_mobilenetv3_edge_320`** | 16.85 MB | **4.42 MB** | **3.81×** | `6.56e-07` | **4.8 ms/img** | 43.8 ms/img |
| **`paddy_v2_convnext_small_prod_320`** | 198.00 MB | **50.23 MB** | **3.94×** | `2.89e-06` | **87.8 ms/img** | 330.8 ms/img |

**Deployment Engineering Takeaways:**
- Strict numerical parity between PyTorch and ONNX Runtime (`max absolute logit diff < 3e-6`).
- **CPU Server Inference:** Use **ONNX FP32** — `MobileNetV3-Large @320px` runs at **`4.8 ms/img` (>200 FPS on CPU)** with zero GPU cost.
- **Storage-Constrained Mobile/Edge:** **Dynamic INT8** cuts model size by nearly **4×** (`MobileNetV3` shrinks to **4.42 MB**), though dynamic dequantization adds overhead on non-VNNI x86 CPUs; for Android deployment, **Static INT8 + NNAPI / TFLite** is recommended.

---

## 7. Repository Structure & Quickstart

```text
Paddy-Guard/
├── notebooks/
│   ├── PaddyGuard_AI_v2_MultiDomain_320px.ipynb   # Main modular v2 notebook (62 cells + executed outputs & plots)
│   └── PaddyGuard_AI_v1_Baseline_224px.ipynb      # Baseline v1 notebook (single-domain comparison)
├── src/
│   ├── knowledge_base.py                          # 10-class agronomic treatment knowledge base
│   ├── inference.py                               # ONNX Runtime engine + Multi-Scale TTA + Calibration + Entropy
│   └── gradcam.py                                 # Dependency-free PyTorch Grad-CAM & heatmap overlay
├── configs/
│   └── class_names.json                           # Canonical classes, calibration temperature (T=0.753), & v2 metrics
├── assets/                                        # 7 real experiment figures extracted from executed v2 notebook
├── app.py                                         # Standalone Gradio app (ready for Hugging Face Spaces)
├── requirements.txt
└── LICENSE
```

### Quickstart
1. **Reproduce Training & ONNX Export on Google Colab (Recommended — L4/T4 GPU):**
   - Direct Google Colab Notebook: [PaddyGuard_AI_v2_MultiDomain_320px.ipynb](https://colab.research.google.com/drive/18yqQnZArqRLigp9Ch48DG_snJv5KzvCa)
   - Public GitHub-to-Colab Mirror: [Open in Colab via GitHub](https://colab.research.google.com/github/Tedyhermawanto21/Paddy-Guard/blob/main/notebooks/PaddyGuard_AI_v2_MultiDomain_320px.ipynb) Exported `.pt` and `.onnx` models are packaged into `/content/paddyguard_v2_portfolio_artifacts.zip`.
2. **Run the Standalone Gradio App Locally / on Hugging Face Spaces:**
   ```bash
   pip install -r requirements.txt
   # Place the exported ONNX file at models/paddy_v2_convnext_small_prod_320_fp32.onnx
   # (or point PADDYGUARD_ONNX_PATH to the 4.42 MB MobileNetV3 Edge model)
   python app.py
   ```

---

## 8. Limitations & Future Work
- **Single-Domain Minority Class (`downy_mildew`, F1 `83.64%`):** Currently sourced only from *Paddy Doctor* (620 canopy images). Collecting local close-up downy mildew field photos will directly lift precision.
- **Co-Occurring / Multi-Label Infections:** Softmax assumes a single dominant class per image; future work will explore multi-label sigmoid classification and lesion-level object detection (`YOLO`) for plants affected by multiple simultaneous pathogens.
- **On-Device Static INT8 Quantization:** Adding a representative calibration dataset for Static INT8 TFLite/ONNX-NNAPI export to achieve sub-20 ms offline inference on low-end Android phones in rural areas without cellular coverage.
