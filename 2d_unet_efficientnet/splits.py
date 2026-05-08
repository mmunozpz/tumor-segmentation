"""
Center-stratified k-fold cross-validation splits for H&N tumor segmentation.

Splits are computed at the *patient* level and then expanded to slices.
This prevents data leakage (slices from the same patient in both train and
val) and ensures each fold contains slices from every center, which is the
primary guard against overfitting to a specific scanner's characteristics.

Filename convention: Center_<center>_<patient>_<slice>_0000.nii
  → sample ID (no modality suffix): Center_<center>_<patient>_<slice>
  → patient key:                    Center_<center>_<patient>

Note on center 04: only 4 patients exist in the training set. With 5 folds,
some validation folds will receive 0 or 1 patients from that center — this
is unavoidable given the data distribution and handled gracefully by
StratifiedKFold (it falls back to preserving ratios as best it can).
"""

from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

RANDOM_SEED: int = 42
N_FOLDS: int = 5


def parse_sample_id(sample_id: str) -> tuple[str, str, str]:
    """Return (center_id, patient_id, slice_id) from a sample ID string.

    Example: 'Center_00_003_0293' → ('00', '003', '0293')
    """
    parts = sample_id.split("_")
    # parts: ['Center', center, patient, slice]
    return parts[1], parts[2], parts[3]


def patient_key(sample_id: str) -> str:
    """Return the patient-level key (center + patient, no slice component)."""
    center, patient, _ = parse_sample_id(sample_id)
    return f"Center_{center}_{patient}"


def make_splits(
    sample_ids: list[str],
    n_folds: int = N_FOLDS,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """Build center-stratified k-fold splits from a list of sample IDs.

    Stratification is done at the patient level using center ID as the
    class label, then slice-level IDs are assigned to the fold of their
    patient.

    Args:
        sample_ids: List of sample ID strings (no modality suffix, no extension).
                    e.g. ['Center_00_000_0179', 'Center_00_000_0387', ...]
        n_folds:    Number of CV folds.
        seed:       Random seed for reproducibility.

    Returns:
        List of n_folds dicts, each containing:
          'fold'  : int   — zero-indexed fold number
          'train' : list[str] — sample IDs for training
          'val'   : list[str] — sample IDs for validation
    """
    if not sample_ids:
        raise ValueError("sample_ids is empty")

    # --- patient-level arrays -------------------------------------------
    # unique patients, preserving first-seen order for determinism
    seen: dict[str, str] = {}  # patient_key → center_id
    for sid in sample_ids:
        key = patient_key(sid)
        if key not in seen:
            center_id, _, _ = parse_sample_id(sid)
            seen[key] = center_id

    patients = np.array(list(seen.keys()))
    centers = np.array(list(seen.values()))

    # --- patient-level stratified k-fold --------------------------------
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    # patient → fold index
    patient_to_fold: dict[str, int] = {}
    for fold_idx, (_, val_idx) in enumerate(skf.split(patients, centers)):
        for idx in val_idx:
            patient_to_fold[patients[idx]] = fold_idx

    # --- expand to slice level ------------------------------------------
    folds: list[dict] = [{"fold": i, "train": [], "val": []} for i in range(n_folds)]
    for sid in sample_ids:
        fold_idx = patient_to_fold[patient_key(sid)]
        for i, fold in enumerate(folds):
            if i == fold_idx:
                fold["val"].append(sid)
            else:
                fold["train"].append(sid)

    return folds


def splits_from_dir(
    ct_dir: str | Path,
    n_folds: int = N_FOLDS,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """Convenience wrapper: read sample IDs from a CT directory and split.

    Args:
        ct_dir:  Directory containing CT NIfTI files (*_0000.nii[.gz]).
        n_folds: Number of CV folds.
        seed:    Random seed for reproducibility.

    Returns:
        Same structure as :func:`make_splits`.
    """
    ct_dir = Path(ct_dir)
    files = sorted(ct_dir.glob("*_0000.nii")) + sorted(ct_dir.glob("*_0000.nii.gz"))
    if not files:
        raise FileNotFoundError(f"No CT NIfTI files found in {ct_dir}")

    sample_ids = [
        f.name.replace("_0000.nii.gz", "").replace("_0000.nii", "") for f in files
    ]
    return make_splits(sample_ids, n_folds=n_folds, seed=seed)
