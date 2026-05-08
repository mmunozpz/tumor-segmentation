# Head & Neck Tumor Segmentation — 3-Model Ensemble

**AIRxMic 2026 Challenge · HECKTOR 2025 Dataset**

*María Muñoz · María Terceño · Sergio Cabrera*

---

## Challenge Overview

The goal is to automatically segment primary head and neck (H&N) tumors from 2D CT image slices. H&N cancers rank as the **5th most common malignancy worldwide** and arise in anatomically complex regions critical for speech, swallowing, and breathing — making precise tumor delineation essential for radiotherapy planning.

**Input:** 2D axial slices from CT (required) and FDG-PET (optional).  
**Output:** Binary segmentation mask identifying tumor tissue.  
**Metric:** Dice Score Coefficient (DSC) evaluated on Kaggle, including both tumor-containing and empty slices.

> Both tumor and empty slices are evaluated — correctly predicting empty slices is as important as segmenting tumor slices for clinical applicability.

---

## Our Approach: 3-Model Ensemble

Rather than relying on a single architecture, we trained three complementary segmentation models with diverse inductive biases and combined their predictions via learned ensemble weights optimized on Out-of-Fold (OOF) inference.

All three models share **identical 5-fold cross-validation splits** (center-stratified, patient-level) to prevent data leakage when optimizing ensemble weights.

### Model 1 — U-Net with EfficientNet-B4 + PET-Guided Crop

A classic encoder-decoder U-Net with an EfficientNet-B4 backbone. Instead of resizing the full 512×512 slice, we use the PET hotspot (95th-percentile threshold) to compute a tight bounding box around the most metabolically active region, expand it by a 64 px margin, crop it, and resize to 256×256.

Predictions are **pasted back into 512×512 space** before ensembling, preserving spatial alignment.

| | |
|---|---|
| Encoder | EfficientNet-B4 |
| Input resolution | 256×256 (cropped ROI) |
| Channels | 2 (CT, PET) |
| CT range | [−160, 240] HU → [0, 1] |
| PET normalization | Z-score on non-zero voxels |

### Model 2 — U-Net with EfficientNet-B3 (Full Resolution)

Same encoder-decoder U-Net architecture with a lighter EfficientNet-B3 backbone, operating at the **full 512×512 resolution** with no cropping. A deliberately different PET normalization strategy (clipped to [0, 10] instead of z-score) ensures the two convolutional models capture complementary signal and add diversity to the ensemble.

| | |
|---|---|
| Encoder | EfficientNet-B3 |
| Input resolution | 512×512 (full slice) |
| Channels | 2 (CT, PET) |
| CT range | [−200, 300] HU → [0, 1] |
| PET normalization | Clip [0, 10] → [0, 1] |

### Model 3 — SegFormer (MiT-B2)

A transformer-based segmentation model using the Mix Transformer (MiT-B2) encoder. SegFormer applies **hierarchical attention with overlapping patch embeddings** to produce multi-scale feature representations without positional encodings, giving it a global receptive field that complements the local, convolution-biased U-Net models.

Input uses 3 channels (CT, PET, CT duplicate) to match the expected RGB-style format of the pretrained MiT backbone.

| | |
|---|---|
| Encoder | MiT-B2 (Mix Transformer) |
| Input resolution | 512×512 (full slice) |
| Channels | 3 (CT, PET, CT) |
| CT range | [−200, 300] HU → [0, 1] |
| PET normalization | Clip [0, 15] → [0, 1] |

---

## Ensemble Pipeline

```
          ┌─────────────────────────────────┐
          │         Training Set            │
          │      (3,618 CT+PET slices)      │
          └──────────────┬──────────────────┘
                         │  5-fold CV (same splits for all models)
          ┌──────────────┼──────────────────┐
          ▼              ▼                  ▼
   [Model 1]        [Model 2]          [Model 3]
  U-Net B4 +       U-Net B3          SegFormer
  PET crop         full-res           MiT-B2
          │              │                  │
          └──────────────┼──────────────────┘
                         │  OOF probability maps
                         ▼
               scipy.optimize (SLSQP)
               → learned weights w₁, w₂, w₃
                         │
                         ▼
              Ensemble = w₁·P₁ + w₂·P₂ + w₃·P₃
                         │
              Threshold 0.5 + small-CC removal
                         │
                         ▼
                  submission.csv (RLE)
```

Ensemble weights are found by minimizing negative OOF Dice with `scipy.optimize.minimize` (SLSQP). The learned weights came out nearly uniform (≈ 0.33 each), confirming that each model contributes independently useful signal.

### Test-Time Augmentation

All three models apply **horizontal-flip TTA**: predictions are averaged from the original and horizontally flipped input before ensemble.

### Post-processing

Small connected components (< 32 pixels) are removed from the final binary mask before RLE encoding.

---

## Qualitative Results

The image below shows the ensemble in action on a held-out validation sample. The soft probability map (left) and final binary prediction (right) are compared against the ground-truth contour.

![Ensemble prediction visualization](assets/interpretation.png)

---

## Results

| Model | Val DSC (OOF) | Kaggle Public |
|---|---|---|
| U-Net EfficientNet-B4 (full slice) | — | ~0.754 |
| U-Net EfficientNet-B4 + PET crop | — | ~0.774 |
| **3-Model Ensemble** | **0.837** | — |

---

## Repository Structure

```
tumor-segmentation/
├── final_ensemble.ipynb          # Main submission notebook — runs the full pipeline
├── individual_models/
│   ├── 2d_unet_efficientnet_guided_crop_plan.ipynb   # Model 1 training
│   ├── efficientnet-b3.ipynb                         # Model 2 training
│   └── airadmic_segformer_v4_def.ipynb               # Model 3 training
├── assets/
│   └── interpretation.png        # Ensemble visualization
└── .gitignore
```

`final_ensemble.ipynb` is the **authoritative submission notebook**. It loads pre-trained weights for all three models, runs OOF weight optimization, performs test inference with TTA, and writes `submission.csv`.

---

## Setup & Usage

### Dependencies

```bash
pip install torch torchvision segmentation-models-pytorch albumentations nibabel scikit-learn pandas transformers scipy
```

Python 3.10+, CUDA recommended.

### Step 1 — Train the individual models

Model weights are not included in this repository. You must train each model first using its notebook in `individual_models/`. Run each notebook top-to-bottom on the training data; each will save one checkpoint per fold:

| Notebook | Saves |
|---|---|
| `2d_unet_efficientnet_guided_crop_plan.ipynb` | `guided_eff_fold_<k>_best.pth` (5 files) |
| `efficientnet-b3.ipynb` | `unet_effb3_tta_fold<k>.pth` (5 files) |
| `airadmic_segformer_v4_def.ipynb` | `segformer_best_model_fold_<k>.pt` (5 files) |

### Step 2 — Consolidate weights

Copy all 15 checkpoint files into a **single directory** (e.g. `weights/`). The folder should contain exactly:

```
weights/
├── guided_eff_fold_0_best.pth  …  guided_eff_fold_4_best.pth
├── unet_effb3_tta_fold0.pth    …  unet_effb3_tta_fold4.pth
└── segformer_best_model_fold_0.pt … segformer_best_model_fold_4.pt
```

### Step 3 — Update paths and run the ensemble

Edit the `CFG` class at the top of `final_ensemble.ipynb` to point to your data and weights:

```python
class CFG:
    DATA_ROOT   = Path("/path/to/competition/data")
    WEIGHTS_DIR = Path("/path/to/weights")   # folder from Step 2
```

Then run `final_ensemble.ipynb` top-to-bottom. It will:
1. Build the training DataFrame and assign folds.
2. Run OOF inference across all 3 models × 5 folds.
3. Optimize ensemble weights via SLSQP.
4. Run test inference with TTA.
5. Write `submission.csv`.

---
