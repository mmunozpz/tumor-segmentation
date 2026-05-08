"""
Loss functions for binary medical image segmentation.

DiceFocalLoss is the primary loss: Dice handles macro-level shape accuracy
(directly tied to DSC), Focal handles per-pixel hard-example mining to keep
gradients sharp and suppress false positives on empty slices.

All losses expect raw logits (no sigmoid applied before calling).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss computed on sigmoid-activated logits.

    The smooth term (default=1) stabilises the loss on empty slices where
    both prediction and ground truth are near-zero, preventing 0/0 NaN.
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        p = probs.view(-1)
        t = targets.view(-1)
        intersection = (p * t).sum()
        return 1.0 - (2.0 * intersection + self.smooth) / (
            p.sum() + t.sum() + self.smooth
        )


class BinaryFocalLoss(nn.Module):
    """Binary focal loss: FL = -α (1-p_t)^γ log(p_t).

    Args:
        gamma: Focusing parameter. Higher values down-weight easy negatives
               more aggressively. 2.0 is the standard value from the original
               paper (Lin et al. 2017).
        alpha: Prior class balance weight for the positive class.
               0.25 matches the original paper; set to 0.5 for no weighting.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * (1.0 - p_t) ** self.gamma
        return (focal_weight * bce).mean()


class DiceFocalLoss(nn.Module):
    """Weighted combination of Dice and Focal losses.

    Dice: macro-level shape accuracy, directly optimises DSC.
    Focal: pixel-level hard-example mining, prevents collapse on empty slices.

    Args:
        dice_weight:  Weight for the Dice term (default 0.5).
        focal_weight: Weight for the Focal term (default 0.5).
        dice_smooth:  Smoothing constant passed to DiceLoss.
        focal_gamma:  Focusing parameter passed to BinaryFocalLoss.
        focal_alpha:  Class balance weight passed to BinaryFocalLoss.
    """

    def __init__(
        self,
        dice_weight: float = 0.5,
        focal_weight: float = 0.5,
        dice_smooth: float = 1.0,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.25,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.dice = DiceLoss(smooth=dice_smooth)
        self.focal = BinaryFocalLoss(gamma=focal_gamma, alpha=focal_alpha)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.dice_weight * self.dice(logits, targets) + \
               self.focal_weight * self.focal(logits, targets)
