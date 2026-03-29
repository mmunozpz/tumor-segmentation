# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AIRxMic 2026 — Head and Neck (H&N) Tumor Segmentation Challenge (HECKTOR 2025 dataset). The goal is to train a deep learning model to segment H&N tumors from 2D CT slices using multicentric data, with optional FDG-PET for improved accuracy. Performance is evaluated on Kaggle via Dice Score Coefficient (DSC).

## Data Structure

```
Train/Train/
  imagesCT_Tr/    # CT slices — filenames like Center_00_000_0179_0000.nii
  imagesPET_Tr/   # PET slices co-registered with CT — suffix _0001.nii
  labels_Tr/      # Binary segmentation ground truth — no suffix, e.g. Center_00_000_0179.nii
Test/Test/
  imagesCT_Ts/    # Test CT slices — suffix _0000.nii
  imagesPET_Ts/   # Test PET slices — suffix _0001.nii
```

- ~3,618 training samples, ~878 test samples (NIfTI `.nii` format)
- Per patient: 6 tumor-containing slices + 1–2 empty (non-tumor) slices
- Significant class imbalance (tumor vs. background)
- Multicentric data from 11+ medical centers

## Key Domain Knowledge

- **CT** (`_0000.nii`): anatomical/structural information; primary modality for segmentation
- **PET** (`_0001.nii`): metabolic/functional information; optional but may improve DSC
- Ground truth masks are binary (0 = background, 1 = tumor)
- Tumors may be small, fragmented, or multifocal
- Both empty and non-empty slices must have predictions submitted

## Submission Format

Predictions must be converted from NIfTI to RLE-encoded CSV for Kaggle:

```
ID,Mask
Center_00_001_0282,<RLE string>
...
```

The `mask_to_rle` helper (column-major/Fortran order flattening) and `generate_submission_csv` function are documented in `README.md`. Key dependencies: `nibabel`, `numpy`, `pandas`.

## Architecture Guidance

- Baseline: nnU-Net trained on CT only, no preprocessing, no PET
- The pipeline must cover: data loading (NIfTI via `nibabel`), preprocessing, model training, inference, and NIfTI → RLE conversion
- Final notebook must be **fully reproducible** for external validation on the hidden HECKTOR dataset — all preprocessing, training, and inference steps must be explicit and deterministic

## Evaluation

DSC = 2|A∩B| / (|A|+|B|). Both empty-slice predictions (all zeros) and tumor-slice predictions count toward the score.
