"""
Training script for H&N tumor segmentation.

Usage:
    python train.py \\
        --ct-dir    Train/Train/imagesCT_Tr \\
        --pet-dir   Train/Train/imagesPET_Tr \\
        --label-dir Train/Train/labels_Tr \\
        --output-dir checkpoints \\
        --epochs 50 --batch-size 16 --lr 1e-4

One model is trained per CV fold. The best checkpoint (by validation DSC)
is saved to <output-dir>/fold_<k>_best.pth.

Metrics logged each epoch:
  - train_loss
  - val_loss
  - val_dsc       (overall Dice Score Coefficient, hard threshold @ 0.5)
  - val_dsc_tumor (DSC on non-empty ground-truth slices only)
  - val_dsc_empty (DSC on empty ground-truth slices; 1.0 = no false positives)
  - val_iou       (Jaccard index, stricter than DSC)
"""

import argparse
import json
import os
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset import HNTumorDataset, get_train_transforms, get_val_transforms
from losses import DiceFocalLoss
from model import build_model
from splits import splits_from_dir


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Weighted sampling (2:1 tumor : empty)
# ---------------------------------------------------------------------------

def build_sample_weights(label_dir: Path, sample_ids: list[str]) -> list[float]:
    """Return per-sample weights: 2.0 for tumor slices, 1.0 for empty slices.

    Loads every label file once at startup to determine which slices contain
    tumour. Results are cached to <label_dir>/.sample_weights.json to avoid
    re-reading on subsequent runs.
    """
    cache = label_dir / ".sample_weights.json"
    if cache.exists():
        with open(cache) as f:
            cached = json.load(f)
        # Validate cache covers exactly the current sample set
        if set(cached.keys()) == set(sample_ids):
            return [cached[sid] for sid in sample_ids]

    print("Computing sample weights (runs once, then cached)...")
    weights: dict[str, float] = {}
    for sid in sample_ids:
        for ext in (".nii", ".nii.gz"):
            p = label_dir / (sid + ext)
            if p.exists():
                arr = nib.load(str(p)).get_fdata()
                weights[sid] = 2.0 if arr.max() > 0 else 1.0
                break
        else:
            weights[sid] = 1.0  # fallback: treat as empty if label missing

    with open(cache, "w") as f:
        json.dump(weights, f)

    return [weights[sid] for sid in sample_ids]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute segmentation metrics on a batch.

    Empty-slice DSC convention:
      - GT empty + Pred empty → DSC = 1.0  (correct negative)
      - GT empty + Pred non-empty → DSC = 0.0  (false positive)

    Returns dict with keys: dsc, dsc_tumor, dsc_empty, iou, precision, recall.
    """
    preds = (torch.sigmoid(logits) > threshold).float()

    dsc_list: list[float] = []
    dsc_tumor: list[float] = []
    dsc_empty: list[float] = []
    iou_list: list[float] = []
    precision_list: list[float] = []
    recall_list: list[float] = []

    for pred, target in zip(preds, targets):
        p = pred.view(-1)
        t = target.view(-1)

        tp = (p * t).sum().item()
        fp = (p * (1.0 - t)).sum().item()
        fn = ((1.0 - p) * t).sum().item()

        pred_empty = p.sum().item() == 0
        gt_empty = t.sum().item() == 0

        if pred_empty and gt_empty:
            dsc = 1.0
            iou = 1.0
        else:
            dsc = (2 * tp) / (2 * tp + fp + fn + 1e-8)
            iou = tp / (tp + fp + fn + 1e-8)

        precision = tp / (tp + fp + 1e-8) if not pred_empty else (1.0 if gt_empty else 0.0)
        recall = tp / (tp + fn + 1e-8) if not gt_empty else (1.0 if pred_empty else 0.0)

        dsc_list.append(dsc)
        iou_list.append(iou)
        precision_list.append(precision)
        recall_list.append(recall)

        if gt_empty:
            dsc_empty.append(dsc)
        else:
            dsc_tumor.append(dsc)

    return {
        "dsc": float(np.mean(dsc_list)),
        "dsc_tumor": float(np.mean(dsc_tumor)) if dsc_tumor else float("nan"),
        "dsc_empty": float(np.mean(dsc_empty)) if dsc_empty else float("nan"),
        "iou": float(np.mean(iou_list)),
        "precision": float(np.mean(precision_list)),
        "recall": float(np.mean(recall_list)),
    }


# ---------------------------------------------------------------------------
# Train / validate loops
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        optimizer.zero_grad()
        with autocast(enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    model.eval()
    total_loss = 0.0
    all_logits: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        with autocast(enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks)
        total_loss += loss.item()
        all_logits.append(logits.cpu())
        all_masks.append(masks.cpu())

    metrics = compute_metrics(torch.cat(all_logits), torch.cat(all_masks))
    return total_loss / len(loader), metrics


# ---------------------------------------------------------------------------
# Single fold
# ---------------------------------------------------------------------------

def run_fold(
    fold_idx: int,
    train_ids: list[str],
    val_ids: list[str],
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
) -> float:
    """Train one fold; returns the best validation DSC achieved."""
    seed_everything(args.seed + fold_idx)  # per-fold seed for reproducibility

    # --- datasets ---
    train_ds = HNTumorDataset(
        args.ct_dir, args.pet_dir, args.label_dir,
        transform=get_train_transforms(),
    )
    # Restrict to this fold's IDs via a filtered dataset view
    train_ds.sample_ids = [sid for sid in train_ds.sample_ids if sid in set(train_ids)]

    val_ds = HNTumorDataset(
        args.ct_dir, args.pet_dir, args.label_dir,
        transform=get_val_transforms(),
    )
    val_ds.sample_ids = [sid for sid in val_ds.sample_ids if sid in set(val_ids)]

    # --- weighted sampler for 2:1 tumor:empty ratio ---
    weights = build_sample_weights(Path(args.label_dir), train_ds.sample_ids)
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )

    # num_workers=0 for Windows compatibility; increase on Linux/Mac for speed
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=device.type == "cuda",
    )

    # --- model, optimiser, scheduler ---
    model = build_model(pretrained=not args.no_pretrain).to(device)
    criterion = DiceFocalLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )
    scaler = GradScaler(enabled=device.type == "cuda")

    best_dsc = 0.0
    ckpt_path = output_dir / f"fold_{fold_idx}_best.pth"

    print(f"\n{'='*60}")
    print(f"Fold {fold_idx}  |  train={len(train_ds)}  val={len(val_ds)}")
    print(f"{'='*60}")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, metrics = validate(model, val_loader, criterion, device)
        scheduler.step()

        dsc = metrics["dsc"]
        print(
            f"  epoch {epoch:3d}/{args.epochs}"
            f"  train_loss={train_loss:.4f}"
            f"  val_loss={val_loss:.4f}"
            f"  dsc={dsc:.4f}"
            f"  dsc_tumor={metrics['dsc_tumor']:.4f}"
            f"  dsc_empty={metrics['dsc_empty']:.4f}"
            f"  iou={metrics['iou']:.4f}"
        )

        if dsc > best_dsc:
            best_dsc = dsc
            torch.save(
                {"fold": fold_idx, "epoch": epoch, "dsc": best_dsc,
                 "model_state": model.state_dict()},
                ckpt_path,
            )
            print(f"    ✓ new best DSC={best_dsc:.4f} saved to {ckpt_path}")

    return best_dsc


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train H&N tumor segmentation model")
    p.add_argument("--ct-dir",    required=True, help="CT training directory")
    p.add_argument("--pet-dir",   required=True, help="PET training directory")
    p.add_argument("--label-dir", required=True, help="Label training directory")
    p.add_argument("--output-dir", default="checkpoints", help="Where to save checkpoints")
    p.add_argument("--folds",     type=int, default=5,    help="Number of CV folds")
    p.add_argument("--epochs",    type=int, default=50,   help="Epochs per fold")
    p.add_argument("--batch-size",type=int, default=16,   help="Batch size")
    p.add_argument("--lr",        type=float, default=1e-4, help="Peak learning rate")
    p.add_argument("--seed",      type=int, default=42,   help="Base random seed")
    p.add_argument("--fold",      type=int, default=None,
                   help="Run a single fold index (0-based) instead of all folds")
    p.add_argument("--no-pretrain", action="store_true",
                   help="Disable ImageNet pretraining (for ablation)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    folds = splits_from_dir(args.ct_dir, n_folds=args.folds, seed=args.seed)

    fold_indices = [args.fold] if args.fold is not None else list(range(args.folds))

    best_dscs: list[float] = []
    for fold_idx in fold_indices:
        fold = folds[fold_idx]
        best_dsc = run_fold(
            fold_idx=fold_idx,
            train_ids=fold["train"],
            val_ids=fold["val"],
            args=args,
            device=device,
            output_dir=output_dir,
        )
        best_dscs.append(best_dsc)

    print(f"\n{'='*60}")
    if len(best_dscs) > 1:
        print(f"CV results: {[f'{d:.4f}' for d in best_dscs]}")
        print(f"Mean DSC: {np.mean(best_dscs):.4f}  ±  {np.std(best_dscs):.4f}")
    else:
        print(f"Fold {fold_indices[0]} best DSC: {best_dscs[0]:.4f}")


if __name__ == "__main__":
    main()
