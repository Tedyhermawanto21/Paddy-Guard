# 🌾 PaddyGuard AI — Deteksi Dini Penyakit Tanaman Padi (End-to-End Computer Vision)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-FP32%20%26%20INT8-005CED)](https://onnxruntime.ai/)
[![Gradio](https://img.shields.io/badge/Demo-Gradio-FF7C00)](https://www.gradio.app/)
[![Open In Colab v2](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tedyhermawanto21/Paddy-Guard/blob/main/notebooks/PaddyGuard_AI_v2_MultiDomain_320px.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Sistem deteksi dini **10 kondisi tanaman padi** (9 penyakit/hama utama + sehat) berbasis **Deep Learning Multi-Domain (`320×320`)**, dilengkapi **Explainable AI (Grad-CAM)**, **Kalibrasi Probabilitas (*Temperature Scaling*)**, **Dual OOD Safety Guard**, **optimasi Edge ONNX (FP32 & INT8)**, serta **rekomendasi penanganan agronomi Bahasa Indonesia**.

---

## 1. Masalah Nyata di Lapangan
Di Indonesia dan Asia Tenggara, padi merupakan komoditas pangan strategis. Petani sering terlambat mengenali serangan penyakit daun atau **salah memberikan pestisida** — misalnya menyemprotkan **fungisida** untuk infeksi **bakteri** (*Hawar Daun Bakteri / Kresek*) atau **virus** (*Tungro*, yang hanya bisa dicegah lewat pengendalian vektor Wereng Hijau). Kesalahan ini berujung pada gagal panen, pemborosan biaya, serta pencemaran lahan.

**PaddyGuard AI** dirancang untuk membantu petani dan Petugas Penyuluh Lapangan (PPL) melakukan skrining awal langsung dari kamera HP dengan:
- **Metrik berorientasi dampak:** Mengutamakan **Macro-F1** & **Per-Class Recall** (karena *False Negative* penyakit menular jauh lebih fatal daripada *False Positive*).
- **Transparansi keputusan:** Menampilkan peta panas **Grad-CAM** agar pengguna dapat memverifikasi bahwa AI benar-benar melihat lesi penyakit pada daun, bukan latar tanah/langit.
- **Keamanan rekomendasi:** **Dual Safety Guard** (*Confidence* + *Shannon Entropy*) yang memberi peringatan jika foto buram, terlalu gelap, atau berada di luar domain (*Out-of-Distribution*).

---

## 2. Iterasi Engineering Nyata: `v1` → Audit OOD & Grad-CAM → `v2`

Alih-alih berhenti di angka akurasi tinggi pada satu dataset, proyek ini melalui siklus iterasi nyata berbasis *failure analysis*:

1. **PaddyGuard v1 (`ConvNeXt-Tiny @224px`, Single-Domain *Paddy Doctor* — 10.407 foto):**
   - Mencapai **95.90% Test Accuracy** dan **95.19% Macro-F1** pada holdout test set *Paddy Doctor*.
   - **Failure Audit (OOD Real-World Test):** Saat diuji pada gambar *macro close-up* **Bercak Coklat (`brown_spot`)** dari artikel Dinas Pertanian Buleleng, v1 salah menebak **`tungro` (79.97%)**.
   - **Akar Masalah (Terungkap lewat Grad-CAM):**
     - *Color Shortcut*: model fokus ke area daun menguning terang (khas `tungro` di *Paddy Doctor*), bukan ke bintik coklat kecilnya.
     - *Scale Shift*: *Paddy Doctor* didominasi foto jarak sedang (kanopi rumpun), sedangkan foto uji sangat *close-up*.
     - *Resolution Loss*: di `224×224`, bintik kecil *brown spot* kurang tajam.

2. **PaddyGuard v2 (`ConvNeXt-Small-384 @320px` + `MobileNetV3-Large @320px`, Multi-Domain — 18.253 foto):**
   - **Harmonisasi 3 Dataset AgML (Canopy + Close-Up)** dengan **Domain+Class Stratified Split** (`75% / 12.5% / 12.5%`).
   - **Resolusi `320×320`** (2× jumlah piksel dibanding v1) dengan backbone pretrained `384px` ImageNet-22k.
   - **Anti-Color-Shortcut Augmentation:** Multi-scale crop `(0.45–1.0)`, `ColorJitter` kuat, `RandomGrayscale(p=0.10)`, `RandomAutocontrast`, dan `RandomAdjustSharpness`.
   - **Model EMA (`decay=0.9985`) + Multi-Scale TTA (Full + Center Zoom + Flip)**.
   - **Temperature Scaling Calibration (`T = 0.753`):** Menurunkan **Expected Calibration Error (ECE)** pada Test Set dari **`0.0392` → `0.0072`** (**5.4× lebih terkalibrasi!**).

---

## 3. Dataset Multi-Domain (18.253 Foto Lapangan Asli, 10 Kelas)

| Sumber Dataset (Hugging Face AgML) | Karakteristik Skala | Jumlah Gambar | Cakupan Kelas |
|---|---|---:|---|
| [`Project-AgML/paddy_disease_classification`](https://huggingface.co/datasets/Project-AgML/paddy_disease_classification) (*Paddy Doctor*) | Kanopi / Jarak Sedang | 10.407 | 10 kelas lengkap |
| [`Project-AgML/rice_leaf_disease_classification_india`](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_india) | *Close-Up* Daun | 5.932 | `bacterial_leaf_blight`, `blast`, `brown_spot`, `tungro` |
| [`Project-AgML/rice_leaf_disease_classification_2`](https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_2) | *Close-Up* Lapangan Alami | 1.914 | `bacterial_leaf_blight`, `brown_spot`, `blast` |
| **Total Multi-Domain Split (75% / 12.5% / 12.5%)** | **Canopy + Close-Up** | **18.253** | **Train: 13.689 \| Val: 2.282 \| Test: 2.282** |

![Distribusi Multi-Domain](assets/01_eda_multidomain_distribution.png)

![Perbandingan Canopy vs Close-Up](assets/02_eda_canopy_vs_closeup.png)

---

## 4. Hasil Eksperimen & Evaluasi Cross-Domain (NVIDIA L4 GPU)

### 4.1 Perbandingan Arsitektur (`v1` vs `v2`, Edge vs Production)

| Versi & Model | Dataset & Resolusi | Params | Test Acc | Macro-F1 | TTA Macro-F1 |
|---|---|---:|---:|---:|---:|
| v1 `MobileNetV3-Large` (Edge) | 10.4k Canopy (`224px`) | 4.21 M | 94.49% | 94.02% | 94.42% |
| v1 `ConvNeXt-Tiny` (Prod) | 10.4k Canopy (`224px`) | 27.83 M | 95.90% | 95.19% | 95.15% |
| **v2 `MobileNetV3-Large` (Edge + EMA)** | **18.3k 3-Domain (`320px`)** | **4.21 M** | **96.23%** | **94.74%** | **94.59%** |
| **v2 `ConvNeXt-Small-384` (Prod + EMA)** | **18.3k 3-Domain (`320px`)** | **49.46 M** | **97.02%** | **95.86%** | **95.78%** |

- **Kalibrasi Probabilitas (*Temperature Scaling*, `T = 0.753`):**
  - Validation ECE: `0.0434` → **`0.0083`**
  - Holdout Test ECE: `0.0392` → **`0.0072`**

![Kurva Pelatihan v2](assets/03_v2_training_curves.png)

### 4.2 Evaluasi Cross-Domain per Sumber (Holdout Test Set — 2.282 Foto)

| Domain Test | Jumlah Sampel | Jumlah Kelas | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| `agml_field_closeup` | 238 | 3 | **100.00%** | **100.00%** |
| `agml_india_closeup` | 741 | 4 | **100.00%** | **100.00%** |
| `paddy_doctor_canopy` | 1.303 | 10 | **94.55%** | **93.93%** |
| **ALL COMBINED (Multi-Domain)** | **2.282** | **10** | **96.89%** | **95.78%** |

### 4.3 Performa per Kelas (`ConvNeXt-Small v2 + Multi-Scale TTA`)

| Kelas Penyakit | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `dead_heart` (Sundep) | 1.0000 | 0.9945 | **0.9972** | 181 |
| `brown_spot` (Bercak Coklat) | 0.9924 | 0.9800 | **0.9862** | 401 |
| `bacterial_leaf_blight` (Kresek) | 0.9909 | 0.9733 | **0.9820** | 337 |
| `bacterial_leaf_streak` | 0.9792 | 0.9792 | **0.9792** | 48 |
| `tungro` (Virus Tungro) | 0.9797 | 0.9699 | **0.9748** | 299 |
| `blast` (Penyakit Blas) | 0.9727 | 0.9706 | **0.9717** | 477 |
| `normal` (Sehat) | 0.9589 | 0.9502 | **0.9545** | 221 |
| `bacterial_panicle_blight` | 0.9524 | 0.9524 | **0.9524** | 42 |
| `hispa` (Hama Hispa) | 0.9272 | 0.9598 | **0.9432** | 199 |
| `downy_mildew` (Bulai) | 0.7841 | 0.8961 | **0.8364** | 77 |
| **Macro Average** | **0.9538** | **0.9626** | **0.9578** | **2.282** |

![Normalized Confusion Matrix](assets/04_v2_confusion_matrix.png)

---

## 5. Error Analysis, Field Stress-Test, & Explainable AI (Grad-CAM)

### 5.1 Error Analysis (71 Salah Prediksi dari 2.282 Foto Test — 3.11%)
Audit terhadap *Top-9 High-Confidence Misclassifications* menunjukkan sebagian besar kekeliruan terjadi pada kelas **`downy_mildew`** (precision `78.41%`) pada foto jarak jauh (*canopy*) yang memiliki gejala klorosis dini tumpang tindih dengan `normal` / `hispa`.

![Error Analysis Top-9](assets/05_v2_error_analysis_hard_cases.png)

### 5.2 Field & OOD Robustness Stress-Test (500 Sampel Test Terdegradasi)

| Skenario Uji Lapangan | Accuracy | Macro-F1 | Penurunan Macro-F1 |
|---|---:|---:|---:|
| Normal (Multi-Domain Baseline) | 96.40% | **93.97%** | — |
| Cahaya Gelap / Mendung (`0.45×`) | 95.80% | **93.45%** | `-0.52%` |
| **Saturasi Kuning Ekstrem (Uji Anti-Shortcut)** | **95.60%** | **93.41%** | **`-0.56%`** |
| Kamera HP Goyang (`GaussianBlur r=2.2`) | 94.80% | **92.86%** | `-1.11%` |
| Terik Matahari / Silau (`1.65×`) | 94.20% | **92.34%** | `-1.63%` |
| Efek Halus / *Painterly* (Simulasi Ilustrasi) | 94.80% | **91.66%** | `-2.31%` |

![Field Stress-Test](assets/06_v2_field_stress_test.png)

### 5.3 Explainable AI — Grad-CAM (Canopy & Close-Up)
Peta panas Grad-CAM memverifikasi bahwa `ConvNeXt-Small v2` menyorot area lesi bercak pada daun padi di domain *close-up* maupun *canopy*.

![Grad-CAM Explainability](assets/07_v2_gradcam_explainability.png)

---

## 6. Optimasi Edge Deployment (ONNX FP32 vs Dynamic INT8)

| Model (`320×320`) | ONNX FP32 | ONNX INT8 | Rasio Kompresi | Max Logit Diff vs PyTorch | CPU FP32 | CPU INT8 |
|---|---:|---:|---:|---:|---:|---:|
| **`paddy_v2_mobilenetv3_edge_320`** | 16.85 MB | **4.42 MB** | **3.81×** | `6.56e-07` | **4.8 ms/img** | 43.8 ms/img |
| **`paddy_v2_convnext_small_prod_320`** | 198.00 MB | **50.23 MB** | **3.94×** | `2.89e-06` | **87.8 ms/img** | 330.8 ms/img |

**Engineering Insight (Trade-off Deployment Nyata):**
- Paritas numerik PyTorch vs ONNX terjaga sangat ketat (`max logit diff < 3e-6`).
- **Server CPU:** Gunakan **ONNX FP32** — `MobileNetV3-Large @320px` berjalan hanya **`4.8 ms/img` (>200 FPS di CPU)** tanpa GPU!
- **Mobile/Offline Storage:** **Dynamic INT8** memangkas ukuran file hampir **4×** (`MobileNetV3` hanya **4.42 MB**), namun di x86 CPU server tanpa akselerator VNNI lebih lambat akibat *overhead* dekuantisasi dinamis — sehingga untuk Android disarankan **Static INT8 + NNAPI / TFLite**.

---

## 7. Struktur Repository & Cara Menjalankan

```text
Paddy-Guard/
├── notebooks/
│   ├── PaddyGuard_AI_v2_MultiDomain_320px.ipynb   # Notebook utama v2 (62 cell modular + seluruh output & grafik)
│   └── PaddyGuard_AI_v1_Baseline_224px.ipynb      # Notebook baseline v1 (pembanding single-domain)
├── src/
│   ├── knowledge_base.py                          # Basis pengetahuan agronomi 10 kelas Bahasa Indonesia
│   ├── inference.py                               # Engine inferensi ONNX + Multi-Scale TTA + Calibration + Entropy
│   └── gradcam.py                                 # Pure-PyTorch Grad-CAM & overlay
├── configs/
│   └── class_names.json                           # Daftar kelas, temperatur kalibrasi (T=0.753), & metrik v2
├── assets/                                        # 7 grafik hasil eksperimen asli dari Colab
├── app.py                                         # Aplikasi Gradio standalone (siap Hugging Face Spaces)
├── requirements.txt
└── LICENSE
```

### Quickstart
1. **Latih & Ekspor Model di Google Colab (Disarankan — L4/T4 GPU):**
   Klik badge **Open in Colab** di atas untuk menjalankan `notebooks/PaddyGuard_AI_v2_MultiDomain_320px.ipynb`. File `.onnx` dan `.pt` otomatis tersimpan di `/content/paddyguard_v2_portfolio_artifacts.zip`.
2. **Jalankan Aplikasi Gradio Lokal / Hugging Face Spaces:**
   ```bash
   pip install -r requirements.txt
   # Letakkan file hasil ekspor ONNX ke models/paddy_v2_convnext_small_prod_320_fp32.onnx
   # (atau atur env PADDYGUARD_ONNX_PATH untuk model MobileNetV3 Edge 4.42 MB)
   python app.py
   ```

---

## 8. Limitasi & Rencana Pengembangan (Future Work)
- **Kelas `downy_mildew` (F1 `83.64%`):** Masih hanya berasal dari 1 domain (`paddy_doctor_canopy`, 620 foto) — penambahan foto *close-up* penyakit bulai dari lahan sawah Indonesia akan meningkatkan *precision* secara signifikan.
- **Multi-Label / Gejala Campuran:** Saat ini model mengasumsikan 1 penyakit dominan per foto (*single-label softmax*); pengembangan berikutnya dapat menggunakan *multi-label sigmoid* + deteksi objek (`YOLOv8/YOLO11`) untuk menandai beberapa lesi penyakit sekaligus dalam satu rumpun padi.
- **Static INT8 + TFLite/CoreML Export:** Untuk akselerasi latensi langsung pada NPU/DSP smartphone Android kelas menengah ke bawah di area sawah tanpa sinyal internet.
