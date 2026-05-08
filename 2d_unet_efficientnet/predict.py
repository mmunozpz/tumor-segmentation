"""
Inference and submission generation for H&N tumor segmentation.

Loads every fold checkpoint found in --checkpoint-dir, runs inference on
all test images, averages the sigmoid probability maps across folds (soft
ensemble), upsamples back to original 512×512 resolution, applies a binary
threshold, and writes submission.csv in Kaggle RLE format.

Usage:
    python predict.py \\
        --ct-dir  Test/Test/imagesCT_Ts \\
        --pet-dir Test/Test/imagesPET_Ts \\
        --checkpoint-dir checkpoints \\
        --output  submission.csv

Optional flags:
    --threshold FLOAT   Binarisation threshold on averaged probabilities (default 0.5).
                        Tune this on the validation set: lower → more recall,
                        higher → fewer false positives on empty slices.
    --orig-size INT      Original image size to upsample predictions to (default 512).
    --no-tta            Disable test-time augmentation (horizontal flip TTA).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import HNTumorDataset, get_val_transforms
from model import build_model


# ---------------------------------------------------------------------------
# RLE encoding  (column-major / Fortran order — matches Kaggle evaluator)
# ---------------------------------------------------------------------------

def mask_to_rle(mask: np.ndarray) -> str:
    """Convert a 2D binary mask to a run-length encoded string.

    Uses column-major (Fortran) order, consistent with the reference
    implementation provided in the challenge README.

    Args:
        mask: 2D numpy array of dtype uint8 with values in {0, 1}.

    Returns:
        Space-separated RLE string, or "" for an all-zero mask.
    """
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    if len(runs) == 0:
        return ""
    return " ".join(map(str, runs))


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_checkpoint(ckpt_path: Path, device: torch.device) -> nn.Module:
    """Load a fold checkpoint and return the model in eval mode."""
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    dsc = ckpt.get("dsc", float("nan"))
    epoch = ckpt.get("epoch", "?")
    print(f"  Loaded {ckpt_path.name}  (epoch={epoch}, val_dsc={dsc:.4f})")
    return model


def find_checkpoints(checkpoint_dir: Path) -> list[Path]:
    """Return fold checkpoint paths sorted by fold index."""
    ckpts = sorted(checkpoint_dir.glob("fold_*_best.pth"))
    if not ckpts:
        raise FileNotFoundError(
            f"No fold checkpoints found in {checkpoint_dir}. "
            "Run train.py first."
        )
    return ckpts


# ---------------------------------------------------------------------------
# Single-model inference  (returns probabilities at model resolution)
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_tta: bool = True,
) -> np.ndarray:
    """Run inference and return sigmoid probability maps.

    Args:
        model:    Trained segmentation model (eval mode).
        loader:   DataLoader for test images (shuffle=False).
        device:   Torch device.
        use_tta:  If True, average predictions with their horizontal flip
                  (test-time augmentation). Adds ~0–1 DSC points for free.

    Returns:
        Float32 numpy array of shape (N, H, W) in model output resolution.
    """
    all_probs: list[np.ndarray] = []

    for batch in loader:
        # test mode returns a single tensor (no mask)
        images = batch.to(device) if isinstance(batch, torch.Tensor) else batch[0].to(device)

        logits = model(images)
        probs = torch.sigmoid(logits).squeeze(1)  # (B, H, W)

        if use_tta:
            logits_flip = model(torch.flip(images, dims=[-1]))
            probs_flip = torch.sigmoid(logits_flip).squeeze(1)
            # un-flip and average
            probs = (probs + torch.flip(probs_flip, dims=[-1])) * 0.5

        all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_probs, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Ensemble + submission generation
# ---------------------------------------------------------------------------

def upsample_probs(probs: np.ndarray, orig_size: int) -> np.ndarray:
    """Bilinear upsample a (N, H, W) probability array to (N, orig_size, orig_size).

    Upsampling before thresholding produces cleaner boundaries than
    thresholding first and then resizing with nearest-neighbour.
    """
    t = torch.from_numpy(probs).unsqueeze(1)  # (N, 1, H, W)
    t = F.interpolate(t, size=(orig_size, orig_size), mode="bilinear", align_corners=False)
    return t.squeeze(1).numpy().astype(np.float32)


def generate_submission(
    ct_dir: str | Path,
    pet_dir: str | Path,
    checkpoint_dir: str | Path,
    output_csv: str | Path,
    threshold: float = 0.5,
    orig_size: int = 512,
    batch_size: int = 16,
    use_tta: bool = True,
) -> None:
    """Full inference pipeline: ensemble all folds → submission CSV.

    Args:
        ct_dir:          Test CT directory.
        pet_dir:         Test PET directory.
        checkpoint_dir:  Directory containing fold_*_best.pth checkpoints.
        output_csv:      Output path for submission CSV.
        threshold:       Binarisation threshold (default 0.5).
        orig_size:       Native image size to upsample predictions to.
        batch_size:      Inference batch size.
        use_tta:         Enable horizontal flip TTA.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    checkpoint_dir = Path(checkpoint_dir)
    ckpts = find_checkpoints(checkpoint_dir)
    print(f"\nFound {len(ckpts)} fold checkpoint(s):")

    # Build test dataset (no labels)
    test_ds = HNTumorDataset(
        ct_dir=ct_dir,
        pet_dir=pet_dir,
        label_dir=None,
        transform=get_val_transforms(),
    )
    # num_workers=0 for Windows; increase on Linux/Mac
    loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=0
    )
    n_samples = len(test_ds)
    print(f"\nTest samples: {n_samples}")

    # Accumulate probability sums across folds
    prob_sum: np.ndarray | None = None

    for ckpt_path in ckpts:
        model = load_checkpoint(ckpt_path, device)
        probs = predict_probs(model, loader, device, use_tta=use_tta)
        # probs shape: (N, model_H, model_W)
        if prob_sum is None:
            prob_sum = probs
        else:
            prob_sum += probs
        del model  # free VRAM between folds

    avg_probs = prob_sum / len(ckpts)  # (N, model_H, model_W)

    # Upsample to original resolution before thresholding
    print(f"\nUpsampling {avg_probs.shape[1]}x{avg_probs.shape[2]} -> {orig_size}x{orig_size}...")
    avg_probs = upsample_probs(avg_probs, orig_size)  # (N, orig_size, orig_size)

    # Build CSV
    print(f"Threshold: {threshold}  |  Generating RLE masks...")
    rows = []
    n_tumor = 0
    for i, sid in enumerate(test_ds.sample_ids):
        mask = (avg_probs[i] > threshold).astype(np.uint8)
        rle = mask_to_rle(mask)
        rows.append({"ID": sid, "Mask": rle})
        if mask.sum() > 0:
            n_tumor += 1

    df = pd.DataFrame(rows)
    output_csv = Path(output_csv)
    df.to_csv(output_csv, index=False)

    print(f"\nSubmission saved: {output_csv}")
    print(f"  Total samples : {n_samples}")
    print(f"  Non-empty preds: {n_tumor} ({100*n_tumor/n_samples:.1f}%)")
    print(f"  Empty preds    : {n_samples - n_tumor} ({100*(n_samples-n_tumor)/n_samples:.1f}%)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ensemble inference → submission.csv")
    p.add_argument("--ct-dir",          required=True,  help="Test CT directory")
    p.add_argument("--pet-dir",         required=True,  help="Test PET directory")
    p.add_argument("--checkpoint-dir",  default="checkpoints",
                   help="Directory containing fold_*_best.pth files")
    p.add_argument("--output",          default="submission.csv",
                   help="Output CSV path")
    p.add_argument("--threshold",       type=float, default=0.5,
                   help="Binarisation threshold on ensemble probabilities")
    p.add_argument("--orig-size",       type=int,   default=512,
                   help="Native image resolution to upsample predictions to")
    p.add_argument("--batch-size",      type=int,   default=16)
    p.add_argument("--no-tta",          action="store_true",
                   help="Disable horizontal flip TTA")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_submission(
        ct_dir=args.ct_dir,
        pet_dir=args.pet_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_csv=args.output,
        threshold=args.threshold,
        orig_size=args.orig_size,
        batch_size=args.batch_size,
        use_tta=not args.no_tta,
    )
