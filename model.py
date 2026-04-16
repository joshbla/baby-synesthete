"""
Small conditional U-Net for DDPM.

Input:  noisy image (3 ch) concatenated with spectrogram (1 ch) = 4 channels
Output: predicted noise (3 channels)
"""

import math

import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_proj = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, out_ch))
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x, t):
        h = self.conv1(self.act(self.norm1(x)))
        h = h + self.t_proj(t)[:, :, None, None]
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, in_ch=4, out_ch=3, base=32, t_dim=256):
        super().__init__()

        self.t_embed = nn.Sequential(
            SinusoidalPosEmb(t_dim),
            nn.Linear(t_dim, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim),
        )

        # Encoder
        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)
        self.down1_res = ResBlock(base, base, t_dim)
        self.down1 = nn.Conv2d(base, base, 4, 2, 1)              # 64 → 32
        self.down2_res = ResBlock(base, base * 2, t_dim)
        self.down2 = nn.Conv2d(base * 2, base * 2, 4, 2, 1)      # 32 → 16

        # Bottleneck
        self.mid1 = ResBlock(base * 2, base * 2, t_dim)
        self.mid2 = ResBlock(base * 2, base * 2, t_dim)

        # Decoder
        self.up2 = nn.ConvTranspose2d(base * 2, base * 2, 4, 2, 1)  # 16 → 32
        self.up2_res = ResBlock(base * 4, base, t_dim)               # cat skip2
        self.up1 = nn.ConvTranspose2d(base, base, 4, 2, 1)          # 32 → 64
        self.up1_res = ResBlock(base * 2, base, t_dim)               # cat skip1

        self.out_norm = nn.GroupNorm(8, base)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(base, out_ch, 3, padding=1)

    def forward(self, x, spec, t):
        """
        x:    (B, 3, H, W) noisy image in [-1, 1]
        spec: (B, 1, H, W) mel spectrogram in [0, 1]
        t:    (B,) integer timestep
        """
        te = self.t_embed(t)

        h = self.in_conv(torch.cat([x, spec], dim=1))

        s1 = self.down1_res(h, te)
        h = self.down1(s1)
        s2 = self.down2_res(h, te)
        h = self.down2(s2)

        h = self.mid1(h, te)
        h = self.mid2(h, te)

        h = self.up2(h)
        h = self.up2_res(torch.cat([h, s2], 1), te)
        h = self.up1(h)
        h = self.up1_res(torch.cat([h, s1], 1), te)

        return self.out_conv(self.out_act(self.out_norm(h)))
