AIRxMic 2026 - HN Tumor Segmentation
Goal: train a DL model to segment HN tumors on CT 2D slices with multicentric data. Evaluation on an external set

Overview
The objective of this challenge is to develop a DL-based model for the automatic segmentation of primary head and neck tumors from CT images.

Participants are expected to design and implement a complete pipeline that:

Takes as input CT images (2D slices).
Outputs binary segmentation masks identifying tumor tissue.
The use of FDG-PET images is optional and may be exploited to improve performance, but it is not mandatory. The primary evaluation will be performed on tumor segmentation accuracy.

Description
Head and Neck (H&N) cancers represent a major global health burden and are among the most common malignancies worldwide, ranking as the 5th leading cancer by incidence. These cancers arise in anatomically complex regions that include critical organs responsible for speech, swallowing, breathing, and vision. As a result, both diagnosis and treatment planning are particularly challenging. Radiotherapy, often combined with systemic therapies such as cetuximab or chemotherapy, is a cornerstone of treatment for locally advanced H&N cancers. Despite advances in treatment techniques, locoregional failure rates remain high, affecting up to 40% of patients within the first two years after treatment. Early identification of tumor extent and precise delineation of malignant tissue are therefore essential for optimal treatment planning, dose escalation strategies, and outcome prediction. Medical imaging plays a central role in this process. In particular:

Computed Tomography (CT) provides high-resolution anatomical information and is routinely used for radiotherapy planning.
Fluorodeoxyglucose Positron Emission Tomography (FDG-PET) provides functional and metabolic information that highlights hypermetabolic tumor tissue.
The combination of PET and CT imaging offers complementary and synergistic information, making PET/CT a powerful modality for tumor detection, segmentation, and characterization. However, manual delineation of tumors and lymph nodes on PET/CT images is time- consuming, subject to inter-observer variability, and difficult to scale to large clinical cohorts. This motivates the development of automatic and robust segmentation algorithms based on modern image analysis techniques, including machine learning and deep learning.

Evaluation
Model performance will be evaluated automatically on Kaggle using the Dice Score Coefficient (DSC):

$$DSC = \frac{2 | A \cap B |}{|A|+|B|}$$

where:

A is the predicted segmentation.
B is the ground truth segmentation.
Test Data
Both empty and non-empty slices will be evaluated (not segmenting empty slices is also important to ensure clinical application).

Students will have access to a public leaderboard during the challenge, with the performance of their models on the test set.

We have trained a baseline model, which is essentially an nnU-Net trained on all CT data (from the training dataset), with no preprocessing and no PET images. You are expected to improve the baseline DSC achieved by our model.

External data
In addition to the Kaggle evaluation, final models will be validated on an external database that is not accessible to participants. To enable this external validation:

Each group must submit a final, fully reproducible notebook.
The notebook must be clearly documented, well structured, and well commented.
All preprocessing, training, and inference steps must be explicitly described.
Therefore, before the final presentation, we will:

Execute the submitted notebooks on the external dataset.
Generate predictions.
Evaluate performance using the same evaluation framework.

Kaggle submission format converter:
import os
import argparse
import nibabel as nib
import numpy as np
import pandas as pd

def mask_to_rle(mask: np.ndarray) -> str:
"""
Convert a binary mask to RLE (Run-Length Encoding).

    Args:
        mask: 2D or 3D numpy array of 0s and 1s

    Returns:
        RLE string
    """
    pixels = mask.flatten(order='F')  # column-major flattening is standard
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]

    return " ".join(map(str, runs))

def generate_submission_csv(predictions_folder: str, output_csv: str):
"""
Reads all NIfTI prediction masks in a folder, converts them to RLE, and
writes a submission CSV.

    Args:
        predictions_folder: path to folder containing predicted NIfTI files
        output_csv: path to save the submission CSV
    """
    rows = []

    # Get sorted list of prediction files
    files = sorted(os.listdir(predictions_folder))

    for f in files:
        if f.endswith(".nii") or f.endswith(".nii.gz"):
            # ID is filename without extension
            id_ = os.path.splitext(os.path.splitext(f)[0])[0]  # handles .nii.gz

            # Load mask
            mask_path = os.path.join(predictions_folder, f)
            mask = nib.load(mask_path).get_fdata()

            # Convert to binary mask (0/1)ranger
            mask = (mask > 0).astype(np.uint8)

            # Convert to RLE
            rle = mask_to_rle(mask)

            rows.append({"ID": id_, "Mask": rle})

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Submission CSV saved to {output_csv}")

if **name** == "**main**":
parser = argparse.ArgumentParser(
description="Convert NIfTI prediction masks to RLE format for submission."
)
parser.add_argument(
"-i", "--input",
type=str,
required=True,
help="Path to folder containing predicted NIfTI files"
)
parser.add_argument(
"-o", "--output",
type=str,
required=True,
help="Path to save the output submission CSV"
)

    args = parser.parse_args()
    generate_submission_csv(args.input, args.output)

All data used in this project are derived from the HECKTOR (Head and Neck Tumor Segmentation and Outcome Prediction) 2025 challenge: (https://hecktor25.grand-challenge.org/). HECKTOR is a well-established international benchmark in the medical image analysis community. The 2025 edition, presented at MICCAI 2025, significantly expanded the scale, diversity, and clinical relevance of the dataset, making it one of the largest multicentric PET/CT collections available for head and neck cancer research. The original HECKTOR 2025 database includes more than 1,200 patients from over 11 centers. For this course challenge, a curated subset of the data is provided.

Training data (Train)
imagesCT_Tr: CT slices in NIfTI format.
imagesPET_Tr: PET slices, co-registered with CT slices, in NIfTI format.
labels_Tr: segmentations in NIfTI format.
Ground-truth segmentations were produced by clinical experts using standardized contouring guidelines. Students should be aware that tumors may be small, fragmented, or multifocal; and a significant class imbalance exists between tumor and background.

Test data
imagesCT_Ts: test CT Slices
imagesPET_Ts: test PET slices, co-registered with CT slices, in NIfTI format.
Important information
For each patient we have included 6 2D slices containing the tumor, and 2 without the tumor. If the number of two-dimensional slices containing tumor was below 6, we only provide one empty two-dimensional slice, and the remaining ones all contain tumor. It is up to you to decide if you want to use all the slices for every patient or not. However, for the test set, you need to upload the prediction for every image (whereas it contains tumor or not).

Participants must generate segmentation predictions for the test images and submit them to Kaggle in the form of a CSV file.

Predictions are generated as segmentation masks (e.g., in NIfTI format).
These predictions must then be converted into the required CSV format following RLE format.
A reference script is provided to convert NIfTI segmentation outputs into RLE format.

The data is structured as Train/Train/imagesCT_Tr (where files are Center_00_000_0179_0000.nii), Train/Train/imagesPET_Tr (where files are Center_00_000_0179_0001.nii), Train/Train/labels_Tr (where files are Center_00_000_0179.nii)
and then Test/Test/imagesCT_Ts (again with .nii Center_00_001_0282_0000.nii) and Test/Test/imagesPET_Ts (with .nii like Center_00_001_0282_0001.nii )
