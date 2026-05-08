"""
Model factory for H&N tumor segmentation.

Supported architectures:
  - "unet": 2D U-Net with configurable SMP encoder (default: EfficientNet-B4).
  - "attention_resunet": Attention ResUNet with ResNet34 encoder (Oktay et al. 2018).

Both output raw logits of shape (B, 1, H, W). Apply sigmoid for probabilities.
Input: 2-channel tensor (CT + PET), shape (B, 2, H, W).

Usage:
    model = build_model(arch="attention_resunet")   # new architecture
    model = build_model(arch="unet")                # original baseline
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import segmentation_models_pytorch as smp
except ImportError as exc:
    raise ImportError(
        "segmentation-models-pytorch is required. "
        "Install with: pip install segmentation-models-pytorch"
    ) from exc

try:
    import torchvision.models as tvm
except ImportError as exc:
    raise ImportError("torchvision is required. Install with: pip install torchvision") from exc


# ---------------------------------------------------------------------------
# Attention ResUNet building blocks
# ---------------------------------------------------------------------------

class AttentionGate(nn.Module):
    """Soft spatial attention gate (Oktay et al. 2018).

    Reweights skip-connection features `x` using a gating signal `g` from the
    coarser decoder level. Suppresses irrelevant background regions and sharpens
    focus on task-relevant spatial locations.

    Args:
        F_g:   channels in gating signal g (from decoder).
        F_x:   channels in skip connection x (from encoder).
        F_int: intermediate channel dimension (typically F_x // 2).
    """

    def __init__(self, F_g: int, F_x: int, F_int: int) -> None:
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_x, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # upsample g to match x's spatial size
        g_up = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False)
        phi = F.relu(self.W_g(g_up) + self.W_x(x), inplace=True)
        alpha = self.psi(phi)          # (B, 1, H, W) — soft attention map
        return alpha * x               # reweighted skip features


class ResidualConvBlock(nn.Module):
    """Double conv block with a residual shortcut.

    conv→BN→ReLU→conv→BN + 1×1 shortcut (if in_ch ≠ out_ch) → ReLU
    """

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x) + self.shortcut(x))


class AttentionResUNet(nn.Module):
    """Attention ResUNet for 2D binary medical image segmentation.

    Encoder: ResNet34 pretrained on ImageNet, adapted for `in_channels` input.
    Decoder: 4 upsampling stages, each with an attention gate on the skip
             connection followed by a residual double-conv block.

    The first conv weights are adapted for `in_channels` by averaging the
    pretrained 3-channel weights — preserving ImageNet statistics (same
    strategy used by SMP for multi-channel inputs).

    Args:
        in_channels:  Number of input channels (2 = CT + PET).
        out_channels: Number of output channels (1 = binary segmentation).
        pretrained:   If True, load ImageNet weights for the encoder.
    """

    # ResNet34 feature-pyramid channel sizes per stage
    ENC_CHANNELS = [64, 64, 128, 256, 512]   # stem, l1, l2, l3, l4
    BOTTLENECK_CH = 1024

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        # ---- encoder (ResNet34) ----------------------------------------
        weights = tvm.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tvm.resnet34(weights=weights)

        # Adapt first conv for in_channels != 3
        if in_channels != 3:
            old_conv = backbone.conv1
            new_conv = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            if pretrained:
                # Average pretrained RGB weights → 1 channel, then tile
                w_avg = old_conv.weight.data.mean(dim=1, keepdim=True)  # (64,1,7,7)
                new_conv.weight.data = w_avg.repeat(1, in_channels, 1, 1)
            backbone.conv1 = new_conv

        # Split backbone into named stages for skip connections
        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # /2, 64ch
        self.pool = backbone.maxpool                                              # /4
        self.enc1 = backbone.layer1   # /4, 64ch
        self.enc2 = backbone.layer2   # /8, 128ch
        self.enc3 = backbone.layer3   # /16, 256ch
        self.enc4 = backbone.layer4   # /32, 512ch

        # ---- bottleneck -------------------------------------------------
        self.bottleneck = ResidualConvBlock(512, self.BOTTLENECK_CH)

        # ---- decoder stages (bottom → top) ------------------------------
        #  d4: 1024 up + attn(256) → ResConv(1024+256 → 256)
        #  d3:  256 up + attn(128) → ResConv( 256+128 → 128)
        #  d2:  128 up + attn( 64) → ResConv( 128+ 64 →  64)
        #  d1:   64 up + attn( 64) → ResConv(  64+ 64 →  64)
        #  d0:   64 up             → ResConv(  64      →  32)  [no skip]
        dec_configs = [
            (self.BOTTLENECK_CH, 256, 256),   # (F_g, F_x_skip, out_ch)
            (256,                128, 128),
            (128,                64,   64),
            (64,                 64,   64),
        ]
        self.attn_gates = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for F_g, F_x, out_ch in dec_configs:
            self.attn_gates.append(AttentionGate(F_g, F_x, F_int=F_x // 2))
            self.dec_blocks.append(ResidualConvBlock(F_g + F_x, out_ch))

        self.dec_final = ResidualConvBlock(64, 32)

        # ---- output head ------------------------------------------------
        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # encoder
        s0 = self.enc0(x)           # (B, 64, H/2, W/2)
        s1 = self.enc1(self.pool(s0))  # (B, 64, H/4, W/4)
        s2 = self.enc2(s1)          # (B, 128, H/8, W/8)
        s3 = self.enc3(s2)          # (B, 256, H/16, W/16)
        s4 = self.enc4(s3)          # (B, 512, H/32, W/32)

        # bottleneck
        d = self.bottleneck(s4)     # (B, 1024, H/32, W/32)

        # decoder
        skips = [s3, s2, s1, s0]
        for attn, block, skip in zip(self.attn_gates, self.dec_blocks, skips):
            d = F.interpolate(d, size=skip.shape[2:], mode="bilinear", align_corners=False)
            attended = attn(d, skip)
            d = block(torch.cat([d, attended], dim=1))

        # final upsample to input resolution (no skip)
        d = F.interpolate(d, size=x.shape[2:], mode="bilinear", align_corners=False)
        d = self.dec_final(d)

        return self.head(d)          # (B, 1, H, W) — raw logits


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model(
    arch: str = "unet",
    encoder: str = "efficientnet-b4",
    pretrained: bool = True,
    in_channels: int = 2,
) -> nn.Module:
    """Return a segmentation model.

    Args:
        arch:        "unet" (SMP U-Net, default) or "attention_resunet".
        encoder:     For arch="unet": SMP encoder name (e.g. 'efficientnet-b4').
                     For arch="attention_resunet": ignored (uses ResNet34).
        pretrained:  If True, initialise encoder with ImageNet weights.
        in_channels: Number of input channels. 2 = CT + PET (recommended).

    Returns:
        nn.Module outputting raw logits of shape (B, 1, H, W).
    """
    if arch == "attention_resunet":
        return AttentionResUNet(in_channels=in_channels, out_channels=1, pretrained=pretrained)

    if arch == "unet":
        return smp.Unet(
            encoder_name=encoder,
            encoder_weights="imagenet" if pretrained else None,
            in_channels=in_channels,
            classes=1,
            activation=None,
        )

    raise ValueError(f"Unknown arch '{arch}'. Choose 'unet' or 'attention_resunet'.")
