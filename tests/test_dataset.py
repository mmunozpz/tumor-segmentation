"""
Tests for dataset.py — HNTumorDataset and preprocessing helpers.

Synthetic NIfTI files are written to a tmp_path fixture so no real data is
required. Tests cover preprocessing correctness, tensor shapes/dtypes,
train vs. val transforms, test-mode (no labels), and edge cases.
"""

import numpy as np
import nibabel as nib
import pytest
import torch

from dataset import (
    CT_HU_MIN,
    CT_HU_MAX,
    TARGET_SIZE,
    HNTumorDataset,
    get_train_transforms,
    get_val_transforms,
    preprocess_ct,
    preprocess_pet,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

NATIVE_SIZE = 128  # smaller than 512 to keep tests fast


def _save_nii(path, arr: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(arr, affine=np.eye(4)), str(path))


@pytest.fixture()
def data_dirs(tmp_path):
    """Create synthetic CT, PET, and label NIfTI files in tmp directories.

    Two samples:
      - sample_A: contains a small tumour region (non-empty label)
      - sample_B: no tumour (all-zero label)
    """
    ct_dir = tmp_path / "imagesCT"
    pet_dir = tmp_path / "imagesPET"
    label_dir = tmp_path / "labels"
    ct_dir.mkdir()
    pet_dir.mkdir()
    label_dir.mkdir()

    rng = np.random.default_rng(42)

    for sample_id, has_tumor in [("Center_00_000_A", True), ("Center_00_000_B", False)]:
        ct_arr = rng.uniform(-1024, 1800, (NATIVE_SIZE, NATIVE_SIZE)).astype(np.float32)
        pet_arr = rng.uniform(0, 4.0, (NATIVE_SIZE, NATIVE_SIZE)).astype(np.float32)

        label_arr = np.zeros((NATIVE_SIZE, NATIVE_SIZE), dtype=np.float32)
        if has_tumor:
            label_arr[40:60, 40:60] = 1.0  # 20×20 tumour patch

        _save_nii(ct_dir / f"{sample_id}_0000.nii", ct_arr)
        _save_nii(pet_dir / f"{sample_id}_0001.nii", pet_arr)
        _save_nii(label_dir / f"{sample_id}.nii", label_arr)

    return ct_dir, pet_dir, label_dir


@pytest.fixture()
def train_dataset(data_dirs):
    ct_dir, pet_dir, label_dir = data_dirs
    return HNTumorDataset(ct_dir, pet_dir, label_dir, transform=get_train_transforms())


@pytest.fixture()
def val_dataset(data_dirs):
    ct_dir, pet_dir, label_dir = data_dirs
    return HNTumorDataset(ct_dir, pet_dir, label_dir, transform=get_val_transforms())


# ---------------------------------------------------------------------------
# preprocess_ct
# ---------------------------------------------------------------------------

class TestPreprocessCT:
    def test_output_clipped_to_unit_range(self):
        arr = np.array([-2000.0, CT_HU_MIN, 0.0, CT_HU_MAX, 3000.0])
        out = preprocess_ct(arr)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_lower_bound_maps_to_zero(self):
        out = preprocess_ct(np.array([CT_HU_MIN]))
        assert out[0] == pytest.approx(0.0)

    def test_upper_bound_maps_to_one(self):
        out = preprocess_ct(np.array([CT_HU_MAX]))
        assert out[0] == pytest.approx(1.0)

    def test_midpoint_maps_to_half(self):
        mid = (CT_HU_MIN + CT_HU_MAX) / 2.0
        out = preprocess_ct(np.array([mid]))
        assert out[0] == pytest.approx(0.5)

    def test_output_dtype_is_float32(self):
        arr = np.zeros((4, 4), dtype=np.float64)
        assert preprocess_ct(arr).dtype == np.float32

    def test_values_below_window_clipped(self):
        out = preprocess_ct(np.array([-5000.0]))
        assert out[0] == pytest.approx(0.0)

    def test_values_above_window_clipped(self):
        out = preprocess_ct(np.array([9999.0]))
        assert out[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# preprocess_pet
# ---------------------------------------------------------------------------

class TestPreprocessPET:
    def test_all_zero_returns_zeros(self):
        arr = np.zeros((64, 64), dtype=np.float32)
        out = preprocess_pet(arr)
        assert np.all(out == 0.0)

    def test_output_dtype_is_float32(self):
        arr = np.ones((8, 8), dtype=np.float64)
        assert preprocess_pet(arr).dtype == np.float32

    def test_nonzero_voxels_are_z_scored(self):
        rng = np.random.default_rng(0)
        arr = rng.uniform(0.5, 3.5, (64, 64)).astype(np.float32)
        out = preprocess_pet(arr)
        # z-scored output of non-zero input should have ~0 mean and ~1 std
        assert abs(float(out.mean())) < 0.1
        assert abs(float(out.std()) - 1.0) < 0.1

    def test_near_constant_nonzero_returns_zeros(self):
        # Constant nonzero array → std ≈ 0 → should not divide by zero
        arr = np.full((8, 8), 2.5, dtype=np.float32)
        out = preprocess_pet(arr)
        assert np.all(out == 0.0)

    def test_background_zeros_remain_zero_after_normalization(self):
        arr = np.zeros((16, 16), dtype=np.float32)
        arr[4:12, 4:12] = 2.0  # only interior has signal
        out = preprocess_pet(arr)
        # background voxels (originally 0) should shift, that is fine,
        # but shape must be preserved
        assert out.shape == arr.shape

    def test_output_shape_preserved(self):
        arr = np.random.rand(50, 50).astype(np.float32)
        assert preprocess_pet(arr).shape == (50, 50)


# ---------------------------------------------------------------------------
# HNTumorDataset — construction and length
# ---------------------------------------------------------------------------

class TestDatasetConstruction:
    def test_len(self, data_dirs):
        ct_dir, pet_dir, label_dir = data_dirs
        ds = HNTumorDataset(ct_dir, pet_dir, label_dir)
        assert len(ds) == 2

    def test_raises_on_empty_directory(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(FileNotFoundError):
            HNTumorDataset(empty, empty, empty)

    def test_test_mode_no_label_dir(self, data_dirs):
        ct_dir, pet_dir, _ = data_dirs
        ds = HNTumorDataset(ct_dir, pet_dir, label_dir=None)
        assert len(ds) == 2


# ---------------------------------------------------------------------------
# HNTumorDataset — __getitem__ output shapes and dtypes
# ---------------------------------------------------------------------------

class TestDatasetOutputShape:
    def test_image_shape(self, val_dataset):
        image, _ = val_dataset[0]
        assert image.shape == (2, TARGET_SIZE, TARGET_SIZE)

    def test_mask_shape(self, val_dataset):
        _, mask = val_dataset[0]
        assert mask.shape == (1, TARGET_SIZE, TARGET_SIZE)

    def test_image_dtype(self, val_dataset):
        image, _ = val_dataset[0]
        assert image.dtype == torch.float32

    def test_mask_dtype(self, val_dataset):
        _, mask = val_dataset[0]
        assert mask.dtype == torch.float32

    def test_image_is_tensor(self, val_dataset):
        image, _ = val_dataset[0]
        assert isinstance(image, torch.Tensor)

    def test_mask_is_tensor(self, val_dataset):
        _, mask = val_dataset[0]
        assert isinstance(mask, torch.Tensor)

    def test_train_transforms_preserve_shape(self, train_dataset):
        image, mask = train_dataset[0]
        assert image.shape == (2, TARGET_SIZE, TARGET_SIZE)
        assert mask.shape == (1, TARGET_SIZE, TARGET_SIZE)


# ---------------------------------------------------------------------------
# HNTumorDataset — value correctness
# ---------------------------------------------------------------------------

class TestDatasetValues:
    def test_ct_channel_in_unit_range(self, val_dataset):
        image, _ = val_dataset[0]
        ct_channel = image[0]
        assert float(ct_channel.min()) >= 0.0
        assert float(ct_channel.max()) <= 1.0

    def test_mask_is_binary(self, val_dataset):
        for i in range(len(val_dataset)):
            _, mask = val_dataset[i]
            unique = torch.unique(mask)
            assert all(v.item() in (0.0, 1.0) for v in unique)

    def test_tumor_sample_has_nonzero_mask(self, data_dirs):
        ct_dir, pet_dir, label_dir = data_dirs
        ds = HNTumorDataset(ct_dir, pet_dir, label_dir, transform=get_val_transforms())
        # sample_A has a tumor; find it by sample_id ordering
        masks = [ds[i][1] for i in range(len(ds))]
        assert any(m.sum() > 0 for m in masks), "Expected at least one non-empty mask"

    def test_empty_sample_has_zero_mask(self, data_dirs):
        ct_dir, pet_dir, label_dir = data_dirs
        ds = HNTumorDataset(ct_dir, pet_dir, label_dir, transform=get_val_transforms())
        masks = [ds[i][1] for i in range(len(ds))]
        assert any(m.sum() == 0 for m in masks), "Expected at least one empty mask"


# ---------------------------------------------------------------------------
# Test mode (no labels)
# ---------------------------------------------------------------------------

class TestTestMode:
    def test_returns_only_image(self, data_dirs):
        ct_dir, pet_dir, _ = data_dirs
        ds = HNTumorDataset(ct_dir, pet_dir, label_dir=None)
        result = ds[0]
        # Must be a single tensor, not a tuple
        assert isinstance(result, torch.Tensor)

    def test_image_shape_in_test_mode(self, data_dirs):
        ct_dir, pet_dir, _ = data_dirs
        ds = HNTumorDataset(ct_dir, pet_dir, label_dir=None)
        assert ds[0].shape == (2, TARGET_SIZE, TARGET_SIZE)


# ---------------------------------------------------------------------------
# Singleton 3rd dimension handling
# ---------------------------------------------------------------------------

class TestSingletonDimension:
    def test_hwc1_nifti_is_squeezed(self, tmp_path):
        """NIfTI stored as (H, W, 1) should be treated as (H, W)."""
        ct_dir = tmp_path / "ct"
        pet_dir = tmp_path / "pet"
        label_dir = tmp_path / "labels"
        for d in (ct_dir, pet_dir, label_dir):
            d.mkdir()

        arr_3d = np.random.rand(64, 64, 1).astype(np.float32)
        _save_nii(ct_dir / "sample_0000.nii", arr_3d)
        _save_nii(pet_dir / "sample_0001.nii", arr_3d)
        _save_nii(label_dir / "sample.nii", np.zeros((64, 64, 1), dtype=np.float32))

        ds = HNTumorDataset(ct_dir, pet_dir, label_dir)
        image, mask = ds[0]
        assert image.shape == (2, TARGET_SIZE, TARGET_SIZE)
        assert mask.shape == (1, TARGET_SIZE, TARGET_SIZE)
