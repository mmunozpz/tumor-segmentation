# PLAN.md — H&N Tumor Segmentation Pipeline

## Context

- **3,618 training 2D slices** (CT + co-registered PET), **878 test slices**, NIfTI format (~1MB each, likely 512×512)
- Binary segmentation: tumor (1) vs. background (0)
- Per-patient: 6 tumor-containing slices + 1–2 empty — both appear in the test set
- Multicentric data from 11+ centers — **domain shift is the primary generalization risk**
- Baseline: nnU-Net on CT only, no preprocessing, no PET
- Final deliverable: a fully reproducible notebook that runs on an external hidden HECKTOR dataset

---

## 1. Preprocessing Strategy

### CT Windowing (non-negotiable)

Raw CT Hounsfield Units (HU) span ~[-1000, 3000]. For soft-tissue tumor segmentation, clip to a **soft-tissue window: W=400, L=40 → HU range [-160, 240]**, then min-max normalize to [0, 1]. This removes bone and air from the effective dynamic range, which is where the signal lives. Without this, the model wastes capacity learning to ignore irrelevant extremes.

### PET Normalization

PET SUV values vary widely across scanners and centers. Use **per-slice z-score normalization** (subtract mean, divide by std of non-zero voxels). This is more robust to scanner variability than global stats. PET is optional in inference but should be included in training — it is one of the strongest signals for hypermetabolic tumor tissue.

### Spatial Resizing

Resize all slices to **256×256** (from native 512×512). Rationale: tumor structures are coarse enough that half-resolution costs little in accuracy; it halves memory usage and doubles effective batch size, which matters more for stable training on ~3k samples.

### Handling Empty Slices

Do not discard empty slices during training. The test set contains them and predicting all-zeros on empty slices is part of the DSC score. Sample with a **2:1 ratio of tumor-containing to empty** during training — enough to learn the "no tumor" case without drowning the minority class signal.

### Augmentation

Standard spatial: horizontal flip, rotation ±15°, elastic deformation (critical for medical imaging — teaches the model that tissue can deform). Intensity: brightness/contrast jitter ±20% independently per channel (CT and PET). This is especially important for multicenter robustness since each scanner has slightly different intensity calibration. No vertical flip — anatomical orientation matters in H&N.

### Cross-Validation Strategy

**Center-stratified 5-fold CV**: partition folds so each contains slices from all centers. This is essential. Naive random splits will overestimate performance — the real test is generalization to the hidden HECKTOR external dataset, which may come from unseen centers.

---

## 2. Architecture Options

### Option A: 2D U-Net with Pretrained CNN Encoder

A standard encoder-decoder with skip connections, where the encoder is initialized from ImageNet weights (e.g., EfficientNet-B4 or ResNet50 via `segmentation-models-pytorch`). Input: 2-channel tensor (CT + PET stacked).

**Pros:**

- Transfer learning from ImageNet is a concrete, measurable advantage with ~3.6k samples
- Fast training (minutes per epoch on a single GPU), easy to iterate on
- Mature ecosystem: SMP library handles encoder swaps cleanly
- Genuinely reproducible in a single notebook — no framework magic

**Cons:**

- 2D only: no inter-slice context (adjacent slices contain useful anatomical context)
- ImageNet features are RGB-biased; the first-layer weights are a mismatch for medical grayscale — helps but not optimal
- With very small tumors, the skip connections at full resolution are load-bearing; if the encoder downsamples aggressively, small lesions can disappear

---

### Option B: nnU-Net (2D configuration, CT+PET)

The self-configuring medical segmentation framework. Add PET as a second input channel on top of the provided CT-only baseline. nnU-Net auto-tunes patch size, batch size, preprocessing, and post-processing.

**Pros:**

- The single most consistently strong baseline across medical segmentation benchmarks
- Handles preprocessing normalization automatically including per-modality stats
- Built-in ensemble across folds is well-implemented

**Cons:**

- Hard to embed cleanly in a reproducible notebook — nnU-Net runs as a CLI pipeline with intermediate file I/O. The final deliverable requires a clear, documented notebook; nnU-Net makes this painful
- Black-box preprocessing means you cannot easily explain what was done to the external evaluators
- Iteration speed is slow (rigid preprocessing pipeline, hard to experiment with augmentation)
- Environment setup is fragile — a dependency version difference can break the auto-configuration fingerprint

---

### Option C: Swin-UNETR or Transformer-based Segmentation

A hierarchical Swin Transformer encoder paired with a CNN decoder, pretrained on large-scale medical imaging datasets (BTCV, TotalSegmentator via MONAI).

**Pros:**

- Global attention from the first layer — captures long-range dependencies between tumor and surrounding anatomy
- Medical pretraining (vs. ImageNet) is genuinely relevant, especially for H&N
- State of the art on several 3D medical segmentation benchmarks

**Cons:**

- The performance advantage over pretrained CNNs at 2D with ~3.6k samples is unproven and likely marginal — transformers need scale to shine
- 4–6× more GPU memory and compute than Option A; slow iteration
- More hyperparameters, harder to debug
- Complex setup that works against the reproducibility requirement

---

## 3. Loss Function Rationale

### The Problem

Class imbalance is severe: tumors are small structures in large 512×512 (or 256×256) slices. BCE loss will converge to predicting all-background with >99% pixel accuracy and near-zero DSC. This is the most common failure mode for beginners on this kind of task.

### Options

**Dice Loss alone**
Directly optimizes the evaluation metric (DSC). Handles imbalance naturally because it normalizes by predicted + ground-truth mask size. Problem: numerically unstable when both prediction and ground truth are near-zero (empty slices produce 0/0); requires a smoothing term. Also provides no gradient signal for individual hard pixels.

**Focal Loss alone**
Down-weights easy negatives (confident background predictions) and focuses learning on hard pixels. Good for sparse targets. Problem: it's a pixel-level loss — it doesn't optimize DSC directly and can produce fragmented predictions with isolated FP pixels.

**Binary Cross-Entropy alone**
Straightforward, stable. Completely wrong for this task without heavy class weighting. Even with weighting, it cannot match the direct DSC optimization of Dice loss.

**Tversky Loss**
Generalization of Dice with asymmetric FP/FN penalties. Can tune β to penalize false negatives more heavily (prefer recall over precision for tumor delineation). Reasonable choice, but the extra hyperparameter is rarely worth the tuning cost in practice.

### Recommendation: Dice + Focal Combo Loss

```
L = λ_Dice · L_Dice + λ_Focal · L_Focal
```

with λ_Dice = 0.5, λ_Focal = 0.5 as a starting point.

**Why:** Dice loss provides the macro-level shape optimization directly tied to the evaluation metric. Focal loss provides per-pixel hard-example mining that keeps gradients sharp even when the Dice loss plateaus. Together they are more stable and higher-ceiling than either alone. This combination is the de facto standard in competitive medical segmentation (NeurIPS, MICCAI). Add a small ε=1 smooth term to the Dice component to handle empty slices without NaN.

---

## 4. Evaluation Metrics

Track all of the following during development:

| Metric                             | Purpose                                                                   |
| ---------------------------------- | ------------------------------------------------------------------------- |
| **DSC (primary)**                  | Directly matches Kaggle leaderboard metric                                |
| **DSC on empty slices separately** | Measures false positive rate on no-tumor slices — a common failure mode   |
| **DSC on tumor slices separately** | Measures true segmentation quality                                        |
| **IoU (Jaccard)**                  | Stricter than DSC, penalizes over-segmentation more — good for diagnostic |
| **Sensitivity / Recall**           | Are we finding tumors? Clinical priority                                  |
| **Precision**                      | Are predictions clean?                                                    |
| **Per-center DSC**                 | Critical for multicenter generalization audit                             |

The split between empty and tumor-slice DSC is the single most informative diagnostic. A model that scores well overall but has high FP rate on empty slices is aggressively over-segmenting, which will hurt on the external HECKTOR dataset.

---

## 5. Recommended Approach

**2D U-Net with EfficientNet-B4 encoder (pretrained on ImageNet) + CT+PET dual-channel input + Dice+Focal loss + center-stratified 5-fold CV.**

Here is the specific reasoning, in order of importance:

**1. Use PET.** The baseline ignores it. PET SUV uptake is one of the most reliable signals for hypermetabolic tumor tissue — that is literally what FDG-PET is designed to show. Stacking CT and PET as a 2-channel input costs nothing architecturally and is likely the single highest-ROI improvement over the baseline. Adapt the first conv layer to accept 2 channels (average the pretrained RGB weights for the second channel initialization).

**2. Use the pretrained CNN encoder, not nnU-Net.** With 3,618 samples, the reproducibility requirement is the binding constraint. nnU-Net is excellent in research settings but is genuinely difficult to document transparently in a notebook. A clean SMP-based pipeline in PyTorch takes 200 lines of code, can be explained step-by-step, and will run identically on the external dataset without configuration surprises. The performance gap vs. nnU-Net narrows considerably once you add PET and proper augmentation.

**3. Do not use transformers.** Swin-UNETR's advantage over pretrained CNNs only materializes at scale (large datasets or 3D volumes). For 2D with 3.6k samples, the complexity cost far exceeds any marginal accuracy gain. The competition ceiling is set by data quality and preprocessing decisions, not by whether you use attention.

**4. Center-stratified folds, always.** The hidden HECKTOR test set is the real evaluation. Overfitting to a specific center's CT scanner characteristics is the most likely way to score well on Kaggle but fail externally. This is a low-cost, high-importance design decision that changes nothing about the model architecture.

**5. Dice+Focal loss, not Dice alone.** The empty-slice DSC is a second dimension of the evaluation. Focal loss's hard-example mining helps the model learn to suppress false positives on empty slices, which is exactly where pure Dice loss tends to over-predict to avoid the empty-slice instability.

### Implementation Stack

- `torch`, `torchvision`
- `segmentation-models-pytorch` (SMP) — EfficientNet-B4 U-Net
- `nibabel` — NIfTI I/O
- `albumentations` — augmentation pipeline
- `monai` (optional) — if you want Dice+Focal loss out-of-the-box
- `pandas`, `numpy` — submission generation
