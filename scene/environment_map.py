#
# TransmissiveGS: Residual-Guided Disentangled Gaussian Splatting for
# Transmissive Scene Reconstruction and Rendering (NeurIPS 2026)
#
# Copyright (C) 2026, Zhenyu Liang, Xiao Zhang, Tianchao Li, Jack C.P. Cheng, Chi-Keung Tang,
# The Hong Kong University of Science and Technology. All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# Adapted from the EnvLight of GaussianShader (https://github.com/Asparagus15/GaussianShader) and
# Ref-Gaussian (https://github.com/fudan-zvg/ref-gaussian), which build on nvdiffrec
# (https://github.com/NVlabs/nvdiffrec, Copyright (c) 2020-2022 NVIDIA CORPORATION & AFFILIATES).
#

"""Learnable environment map E used in Stage II (paper Sec. 4.2, Eq. 10)."""

import numpy as np
import nvdiffrast.torch as dr
import torch

from scene.cubemap_filter import specular_cubemap
from utils.general_utils import safe_normalize


def _cube_to_dir(s, x, y):
    """Direction of the texel (x, y) in [-1, 1]^2 of cube face s."""
    if s == 0:
        rx, ry, rz = torch.ones_like(x), -y, -x
    elif s == 1:
        rx, ry, rz = -torch.ones_like(x), -y, x
    elif s == 2:
        rx, ry, rz = x, torch.ones_like(x), y
    elif s == 3:
        rx, ry, rz = x, -torch.ones_like(x), -y
    elif s == 4:
        rx, ry, rz = x, -y, torch.ones_like(x)
    else:
        rx, ry, rz = -x, -y, -torch.ones_like(x)
    return torch.stack((rx, ry, rz), dim=-1)


class _CubemapMip(torch.autograd.Function):
    """2x2 average pooling of every cube face, with a seam-aware backward pass."""

    @staticmethod
    def forward(ctx, cubemap):
        return torch.nn.functional.avg_pool2d(cubemap.permute(0, 3, 1, 2), (2, 2)).permute(0, 2, 3, 1).contiguous()

    @staticmethod
    def backward(ctx, dout):
        res = dout.shape[1] * 2
        out = torch.zeros(6, res, res, dout.shape[-1], dtype=torch.float32, device=dout.device)
        for s in range(6):
            gy, gx = torch.meshgrid(torch.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res, device=dout.device),
                                    torch.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res, device=dout.device),
                                    indexing='ij')
            v = safe_normalize(_cube_to_dir(s, gx, gy))
            out[s, ...] = dr.texture(dout[None, ...] * 0.25, v[None, ...].contiguous(), filter_mode='linear',
                                     boundary_mode='cube')
        return out


class EnvironmentMap(torch.nn.Module):
    """Learnable cube map E (stored as logits, radiance = sigmoid) queried by direction.

    `build_mips` pre-filters the cube map with GGX lobes of increasing roughness (split-sum approximation) so that a
    query with roughness rho returns the radiance integrated over the corresponding specular lobe."""

    def __init__(self, resolution=1024, min_res=16, min_roughness=0.08, max_roughness=0.5):
        super().__init__()
        self.min_res = min_res
        self.min_roughness = min_roughness
        self.max_roughness = max_roughness
        self.base = torch.nn.Parameter(torch.zeros(6, resolution, resolution, 3, dtype=torch.float32, device='cuda'))
        self.build_mips()

    def build_mips(self, cutoff=0.99):
        """Rebuild the pre-filtered mip chain from the current cube map (called after each optimisation step)."""
        self.specular = [self.base]
        while self.specular[-1].shape[1] > self.min_res:
            self.specular.append(_CubemapMip.apply(self.specular[-1]))
        for idx in range(len(self.specular) - 1):
            roughness = (idx / (len(self.specular) - 2)) * (self.max_roughness - self.min_roughness) + self.min_roughness
            self.specular[idx] = specular_cubemap(self.specular[idx], roughness, cutoff)
        self.specular[-1] = specular_cubemap(self.specular[-1], 1.0, cutoff)

    def _mip_level(self, roughness):
        """Map roughness in [min_roughness, max_roughness] to mip levels [0, L-2] and (max_roughness, 1] to [L-2, L-1]."""
        return torch.where(
            roughness < self.max_roughness,
            (torch.clamp(roughness, self.min_roughness, self.max_roughness) - self.min_roughness)
            / (self.max_roughness - self.min_roughness) * (len(self.specular) - 2),
            (torch.clamp(roughness, self.max_roughness, 1.0) - self.max_roughness) / (1.0 - self.max_roughness)
            + len(self.specular) - 2)

    def forward(self, directions, roughness):
        """Pre-filtered radiance E(w) for directions (..., 3) and roughness (..., 1)."""
        prefix = directions.shape[:-1]
        if len(prefix) != 3:   # nvdiffrast expects [B, H, W, C]
            directions = directions.reshape(1, 1, -1, directions.shape[-1])
            roughness = roughness.reshape(1, 1, -1, 1)
        light = dr.texture(self.specular[0][None, ...], directions.contiguous(),
                           mip=list(m[None, ...] for m in self.specular[1:]),
                           mip_level_bias=self._mip_level(roughness)[..., 0],
                           filter_mode='linear-mipmap-linear', boundary_mode='cube')
        return torch.sigmoid(light.view(*prefix, -1))

    @torch.no_grad()
    def to_latlong(self, height=256):
        """Equirectangular image (3, height, 2 * height) of the unfiltered cube map, for visualisation."""
        gy, gx = torch.meshgrid(torch.linspace(0.0 + 1.0 / height, 1.0 - 1.0 / height, height, device='cuda'),
                                torch.linspace(-1.0 + 1.0 / (2 * height), 1.0 - 1.0 / (2 * height), 2 * height,
                                               device='cuda'), indexing='ij')
        sintheta, costheta = torch.sin(gy * np.pi), torch.cos(gy * np.pi)
        sinphi, cosphi = torch.sin(gx * np.pi), torch.cos(gx * np.pi)
        directions = torch.stack((sintheta * sinphi, costheta, -sintheta * cosphi), dim=-1)
        image = dr.texture(self.base[None, ...], directions[None, ...].contiguous(), filter_mode='linear',
                           boundary_mode='cube')[0]
        return torch.sigmoid(image).permute(2, 0, 1)
