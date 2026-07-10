# 🦴 Bone Fracture Detection

A deep-learning system that detects bone fractures in X-ray images. The project
covers the full machine-learning lifecycle — dataset cleaning, custom CNN
architecture design, training, evaluation, and a ready-to-use **Streamlit** web
application for inference.

> ⚠️ **Medical disclaimer.** This is a research/educational tool and an
> AI-assisted aid only. It is **not** a certified medical device and must not be
> used to make clinical decisions. Always consult a qualified healthcare
> professional.

---

## Table of Contents

- [Overview](#overview)
- [Results](#results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Web App](#running-the-web-app)
- [Datasets](#datasets)
- [Model Training Pipeline](#model-training-pipeline)
- [Model Architectures](#model-architectures)
- [Inference Details](#inference-details)
- [Reproducing the Results](#reproducing-the-results)
- [Tech Stack](#tech-stack)
- [License](#license)

---

## Overview

The goal is binary classification of musculoskeletal radiographs into
`fractured` / `not fractured`. Four custom convolutional neural networks
(`v1`, `v2_5`, `v3`, `v4`) were designed and trained from scratch, then compared
on a held-out test set. The best-performing models are served through a simple
web UI where a user uploads an X-ray and receives a fracture probability.

Key stages:

1. **Data analysis & cleaning** — two public datasets are merged, analysed, and
   de-duplicated (perceptual/exact hashing) to remove ~3,365 duplicate images.
2. **Preprocessing** — images are converted to grayscale, resized to
   `384 × 384`, and normalised to `[0, 1]`.
3. **Training** — custom CNNs trained with class-weight balancing, early
   stopping, and TensorBoard logging.
4. **Evaluation** — accuracy, precision, recall, F1, and AUC on the test set,
   with confusion matrices and ROC curves.
5. **Deployment** — a Streamlit app for interactive inference.

---

## Results

Performance on the held-out test set:

| Model            | Accuracy | Precision | Recall | F1 Score | AUC    |
|------------------|:--------:|:---------:|:------:|:--------:|:------:|
| **Custom CNN v1**   | **0.9764** | 0.9769 | **0.9781** | **0.9775** | **0.9941** |
| **Custom CNN v2_5** | 0.9520 | **0.9862** | 0.9216 | 0.9528 | 0.9918 |
| Custom CNN v3       | 0.6980 | 0.6590 | 0.8817 | 0.7543 | 0.8118 |
| Custom CNN v4       | 0.7581 | 0.8443 | 0.6620 | 0.7421 | 0.8367 |

- **`v1`** achieves the best overall accuracy and AUC.
- **`v2_5`** has the highest precision (fewest false positives) and is the model
  currently served by the web app.

![Model comparison](plots/model_comparison.png)

Per-model training curves, confusion matrices, and ROC curves are available in
the [`plots/`](plots/) directory.

---

## Project Structure

```
bone_ai/
├── app.py                                  # Streamlit inference web app
├── bone_fracture_analysis_retraining.ipynb # End-to-end training & evaluation notebook
├── requirements.txt                        # Python dependencies
├── plots/                                  # Generated figures (training curves, ROC, confusion matrices)
├── data/                                   # Datasets + split CSVs  (git-ignored, download separately)
├── models/                                 # Final trained models .h5  (git-ignored)
├── checkpoints/                            # Best-epoch checkpoints .h5 (git-ignored)
├── logs/                                   # TensorBoard logs          (git-ignored)
├── LICENSE
└── README.md
```

> **Note:** `data/`, `models/`, `checkpoints/`, and `logs/` are excluded from
> version control because of their size (several GB). See
> [Datasets](#datasets) and [Reproducing the Results](#reproducing-the-results)
> to regenerate them.

---

## Installation

**Prerequisites:** Python 3.10–3.12.

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/bone_ai.git
   cd bone_ai
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Running the Web App

The Streamlit app loads a trained model and classifies uploaded X-ray images.

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (default: <http://localhost:8501>).

Usage:
1. Upload an X-ray image (`.jpg`, `.jpeg`, or `.png`).
2. Click **Detect Fracture**.
3. The app shows the fracture probability and a fractured / not-fractured verdict
   (threshold `0.5`).

> The app expects a trained model at
> `models/custom_cnn_v2_5_retrained.h5`. Train it via the notebook (see below)
> or drop your own compatible `.h5` model at that path.

---

## Datasets

Two publicly available bone-fracture datasets are used and merged:

| Dataset                                  | Images (raw) |
|------------------------------------------|:------------:|
| `Bone_Fracture_Binary_Classification`    | 10,595 |
| `BoneFractureDataset`                     |  9,463 |

After combining and removing duplicate images via hashing:

- **Original combined size:** 13,226 images
- **After de-duplication:** 9,861 images (3,365 duplicates removed)
- **Class balance:** 5,187 fractured / 4,674 not fractured
- **Split:** 70% train / 15% validation / 15% test

Place the datasets under `data/` following the structure referenced by the
notebook, e.g.:

```
data/
├── Bone_Fracture_Binary_Classification/
│   └── {train,val,test}/{fractured,not_fractured}/*.jpg
└── BoneFractureDataset/
    └── {train,test}/{fractured,not_fractured}/*.jpg
```

The notebook writes the cleaned splits to
`data/{final,train,val,test}_data.csv`.

---

## Model Training Pipeline

Everything is orchestrated from
[`bone_fracture_analysis_retraining.ipynb`](bone_fracture_analysis_retraining.ipynb),
organised into three parts:

**Part 1 — Data Analysis & Preprocessing**
- `load_data()` — index images and labels from both datasets, normalising
  directory/file names.
- `analyze_dataset()` — class and split distribution visualisations.
- `calculate_hash()` / `remove_duplicates()` — exact-hash de-duplication.
- `split_dataset()` — stratified 70/15/15 train/val/test split, saved to CSV.

**Part 2 — Model Preparation & Training**
- `preprocess_image()` — grayscale → resize `384×384` → normalise → add channel
  dimension.
- `create_data_generator()` — batched generator with optional class weighting.
- `build_custom_cnn_v1 / v2_5 / v3 / v4()` — the four architectures.
- `train_model()` — training loop with checkpointing (best `val_auc`), early
  stopping, class-weight balancing, and TensorBoard logging.
- `plot_training_history()` — accuracy / loss / AUC curves.

**Part 3 — Evaluation & Comparison**
- `evaluate_model()` — accuracy, precision, recall, F1, AUC + confusion matrix
  and ROC curve.
- Side-by-side comparison of all four models.

---

## Model Architectures

All models take a single-channel `384 × 384` grayscale image and output a
sigmoid fracture probability. They are trained with binary cross-entropy and the
Adam optimiser.

- **Custom CNN v1** — a compact 3-block sequential CNN
  (`Conv → BatchNorm → MaxPool → Dropout`) with filter widths `32 → 64 → 128`,
  followed by a 128-unit dense head. Learning rate `1e-3`. Best overall
  accuracy/AUC.
- **Custom CNN v2_5** — a deeper 4-block network (`32 → 64 → 128 → 256`) with
  **L2 regularisation** and **LeakyReLU** activations for stronger
  generalisation. Learning rate `1e-4`. ~19.3M parameters. Highest precision;
  used in the web app.
- **Custom CNN v3** — an architecture experimenting with skip connections.
- **Custom CNN v4** — an alternative configuration for comparison.

See the notebook's *Model Architectures* section for the exact layer
definitions.

---

## Inference Details

The preprocessing in [`app.py`](app.py) mirrors the training pipeline exactly to
avoid train/serve skew:

1. Convert the image to grayscale.
2. Resize to `384 × 384`.
3. Normalise pixel values to `[0, 1]`.
4. Add channel and batch dimensions → final shape `(1, 384, 384, 1)`.

The model outputs a probability in `[0, 1]`; values `> 0.5` are reported as a
detected fracture.

---

## Reproducing the Results

1. Download and arrange the datasets under `data/` (see [Datasets](#datasets)).
2. Launch Jupyter and open the notebook:
   ```bash
   jupyter notebook bone_fracture_analysis_retraining.ipynb
   ```
3. Run the cells top-to-bottom. This will:
   - clean the data and write the split CSVs,
   - train all four models into `models/` and `checkpoints/`,
   - write figures to `plots/` and TensorBoard logs to `logs/`.
4. Inspect training in TensorBoard:
   ```bash
   tensorboard --logdir logs
   ```
5. Run the web app to serve the trained model.

> **Note:** Training on `384 × 384` grayscale images is compute-intensive; a
> CUDA-capable GPU is strongly recommended.

---

## Tech Stack

- **TensorFlow / Keras** — model definition and training
- **OpenCV** & **Pillow** — image loading and preprocessing
- **NumPy** / **pandas** — data handling
- **scikit-learn** — metrics and dataset splitting
- **matplotlib** / **seaborn** — visualisation
- **Streamlit** — inference web application

Exact pinned versions are in [`requirements.txt`](requirements.txt).

---

## License

Released under the [MIT License](LICENSE). © 2025 Yevhenii Telychko.
