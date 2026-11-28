"""U-Net architectures from notebook cell 8; v2 segmentation uses base width 32."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv2D(nn.Module):
    def __init__(self, in_c: int, out_c: int, drop_p: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
        ]
        if drop_p > 0.0:
            layers.append(nn.Dropout2d(drop_p))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SegUNet25D(nn.Module):
    """2.5D U-Net for 5-organ abdominal MRI segmentation (background + 5 organs)."""

    def __init__(self, in_c: int = 3, num_classes: int = 6, base_c: int = 32):
        super().__init__()
        self.e1 = DoubleConv2D(in_c, base_c)
        self.e2 = DoubleConv2D(base_c, base_c * 2)
        self.e3 = DoubleConv2D(base_c * 2, base_c * 4)
        self.bot = DoubleConv2D(base_c * 4, base_c * 8)

        self.u3 = nn.ConvTranspose2d(base_c * 8, base_c * 4, kernel_size=2, stride=2)
        self.d3 = DoubleConv2D(base_c * 8, base_c * 4)
        self.u2 = nn.ConvTranspose2d(base_c * 4, base_c * 2, kernel_size=2, stride=2)
        self.d2 = DoubleConv2D(base_c * 4, base_c * 2)
        self.u1 = nn.ConvTranspose2d(base_c * 2, base_c, kernel_size=2, stride=2)
        self.d1 = DoubleConv2D(base_c * 2, base_c)
        self.head = nn.Conv2d(base_c, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.bot(F.max_pool2d(e3, 2))

        d3 = self.d3(torch.cat([self.u3(b), e3], dim=1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        return self.head(d1)


class MCResidualRestorer25D(nn.Module):
    """2.5D Residual Restoration U-Net with Monte Carlo Dropout for uncertainty estimation."""

    def __init__(self, in_c: int = 3, base_c: int = 24, drop_p: float = 0.15):
        super().__init__()
        self.e1 = DoubleConv2D(in_c, base_c, drop_p=0.0)
        self.e2 = DoubleConv2D(base_c, base_c * 2, drop_p=0.0)
        self.e3 = DoubleConv2D(base_c * 2, base_c * 4, drop_p=drop_p)
        self.bot = DoubleConv2D(base_c * 4, base_c * 8, drop_p=drop_p)

        self.u3 = nn.ConvTranspose2d(base_c * 8, base_c * 4, kernel_size=2, stride=2)
        self.d3 = DoubleConv2D(base_c * 8, base_c * 4, drop_p=drop_p)
        self.u2 = nn.ConvTranspose2d(base_c * 4, base_c * 2, kernel_size=2, stride=2)
        self.d2 = DoubleConv2D(base_c * 4, base_c * 2, drop_p=0.0)
        self.u1 = nn.ConvTranspose2d(base_c * 2, base_c, kernel_size=2, stride=2)
        self.d1 = DoubleConv2D(base_c * 2, base_c, drop_p=0.0)
        self.res_head = nn.Conv2d(base_c, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.bot(F.max_pool2d(e3, 2))

        d3 = self.d3(torch.cat([self.u3(b), e3], dim=1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        residual = self.res_head(d1)
        return torch.clamp(x[:, 1:2] - residual, 0.0, 1.0)
