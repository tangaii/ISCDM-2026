import torch
from torch import nn


class ConvBlock3D(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False),
            nn.InstanceNorm3d(cout, affine=True),
            nn.GELU(),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False),
            nn.InstanceNorm3d(cout, affine=True),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class AortaClassifier3D(nn.Module):
    """Small 3D baseline designed for the 40-case validation size."""
    def __init__(self, in_channels=1, base=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, base, 3, stride=2, padding=1), nn.InstanceNorm3d(base), nn.GELU(),
            ConvBlock3D(base, base),
            nn.Conv3d(base, base * 2, 3, stride=2, padding=1), nn.InstanceNorm3d(base * 2), nn.GELU(),
            ConvBlock3D(base * 2, base * 2),
            nn.Conv3d(base * 2, base * 4, 3, stride=2, padding=1), nn.InstanceNorm3d(base * 4), nn.GELU(),
            ConvBlock3D(base * 4, base * 4),
            nn.AdaptiveAvgPool3d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(base * 4, base * 2), nn.GELU(), nn.Dropout(0.25), nn.Linear(base * 2, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


class ResidualUNet2p5D(nn.Module):
    """2.5D residual U-Net. Three neighboring NCCT slices predict a contrast map."""
    def __init__(self, in_channels=3, base=32):
        super().__init__()
        self.e1 = ConvBlock3D(in_channels, base)
        self.e2 = ConvBlock3D(base, base * 2)
        self.e3 = ConvBlock3D(base * 2, base * 4)
        self.pool = nn.MaxPool3d((1, 2, 2))
        self.d2 = ConvBlock3D(base * 2 + base * 2, base * 2)
        self.d1 = ConvBlock3D(base + base, base)
        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, (1, 2, 2), (1, 2, 2))
        self.up1 = nn.ConvTranspose3d(base * 2, base, (1, 2, 2), (1, 2, 2))
        self.out = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        # x is [B,3,1,H,W], with the slice-neighbor axis represented by depth.
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        d2 = self.up2(e3)
        d2 = self.d2(torch.cat([d2, e2], 1))
        d1 = self.up1(d2)
        d1 = self.d1(torch.cat([d1, e1], 1))
        return self.out(d1)[:, :, 0]

