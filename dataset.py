"""
HNTumorDataset — loads paired CT+PET NIfTI slices for H&N tumor segmentation.

Each sample is a 2-channel (CT, PET) float32 tensor of shape (2, H, W) paired
with a binary mask of shape (1, H, W). Test mode (no label_dir) returns only
the image tensor.

Preprocessing:
  CT  : clip to soft-tissue HU window [-160, 240], normalize to [0, 1]
  PET : z-score normalize using non-zero voxel statistics (robust to scanner drift)
  Both channels are resized to TARGET_SIZE × TARGET_SIZE.
"""

from pathlib import Path

import albumentations as A
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

CT_HU_MIN: float = -160.0
CT_HU_MAX: float = 240.0
TARGET_SIZE: int = 256


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------

def preprocess_ct(arr: np.ndarray) -> np.ndarray:
    """Clip to soft-tissue HU window and min-max normalize to [0, 1]."""
    arr = np.clip(arr, CT_HU_MIN, CT_HU_MAX)
    arr = (arr - CT_HU_MIN) / (CT_HU_MAX - CT_HU_MIN)
    return arr.astype(np.float32)


def preprocess_pet(arr: np.ndarray) -> np.ndarray:
    """Z-score normalize using non-zero voxel mean and std.

    Using only non-zero voxels avoids the large background region from
    dominating the statistics, which varies across scanners/centers.
    Returns zeros for blank (all-zero) PET slices.
    """
    nonzero = arr[arr > 0]
    if len(nonzero) == 0:
        return np.zeros_like(arr, dtype=np.float32)
    mean = float(nonzero.mean())
    std = float(nonzero.std())
    if std < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mean) / std).astype(np.float32)


# ---------------------------------------------------------------------------
# Albumentations transform factories
# ---------------------------------------------------------------------------

def get_train_transforms() -> A.Compose:
    """Spatial and intensity augmentations for training.

    No vertical flip — anatomical top/bottom orientation is meaningful in H&N.
    RandomBrightnessContrast applies to both channels jointly; independent
    per-channel jitter can be added if multicenter variance is high.
    """
    return A.Compose([
        A.Resize(TARGET_SIZE, TARGET_SIZE),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.ElasticTransform(p=0.3),
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.4,
        ),
    ])


def get_val_transforms() -> A.Compose:
    return A.Compose([
        A.Resize(TARGET_SIZE, TARGET_SIZE),
    ])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class HNTumorDataset(Dataset):
    """PyTorch Dataset for paired CT+PET H&N tumor segmentation slices.

    Args:
        ct_dir:    Directory containing CT NIfTI files (*_0000.nii).
        pet_dir:   Directory containing PET NIfTI files (*_0001.nii).
        label_dir: Directory containing label NIfTI files (*.nii, no suffix).
                   Pass None for test-time inference (no masks returned).
        transform: Albumentations Compose pipeline. If None, only resizes to
                   TARGET_SIZE × TARGET_SIZE.
    """

    def __init__(
        self,
        ct_dir: str | Path,
        pet_dir: str | Path,
        label_dir: str | Path | None = None,
        transform: A.Compose | None = None,
    ) -> None:
        self.ct_dir = Path(ct_dir)
        self.pet_dir = Path(pet_dir)
        self.label_dir = Path(label_dir) if label_dir is not None else None
        self.transform = transform if transform is not None else get_val_transforms()

        ct_files = sorted(self.ct_dir.glob("*_0000.nii")) + sorted(
            self.ct_dir.glob("*_0000.nii.gz")
        )
        if not ct_files:
            raise FileNotFoundError(f"No CT NIfTI files found in {self.ct_dir}")

        self.sample_ids: list[str] = [
            f.name.replace("_0000.nii.gz", "").replace("_0000.nii", "")
            for f in ct_files
        ]

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _load(self, path: Path) -> np.ndarray:
        arr = nib.load(str(path)).get_fdata(dtype=np.float32)
        # Guard against singleton 3rd dimension (e.g. shape (H, W, 1))
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        return arr

    def _find_file(self, directory: Path, stem: str) -> Path:
        """Return the NIfTI path, supporting both .nii and .nii.gz."""
        for ext in (".nii", ".nii.gz"):
            p = directory / (stem + ext)
            if p.exists():
                return p
        raise FileNotFoundError(f"{stem}(.nii|.nii.gz) not found in {directory}")

    def __getitem__(self, idx: int):
        sid = self.sample_ids[idx]

        ct = preprocess_ct(self._load(self._find_file(self.ct_dir, f"{sid}_0000")))
        pet = preprocess_pet(self._load(self._find_file(self.pet_dir, f"{sid}_0001")))

        # Stack to H×W×2 for albumentations (expects channel-last)
        image = np.stack([ct, pet], axis=-1)

        if self.label_dir is not None:
            mask = self._load(self._find_file(self.label_dir, sid))
            mask = (mask > 0).astype(np.float32)
            out = self.transform(image=image, mask=mask)
            image_t = torch.from_numpy(out["image"]).permute(2, 0, 1)  # 2×H×W
            mask_t = torch.from_numpy(out["mask"]).unsqueeze(0)         # 1×H×W
            return image_t, mask_t

        out = self.transform(image=image)
        image_t = torch.from_numpy(out["image"]).permute(2, 0, 1)  # 2×H×W
        return image_t
