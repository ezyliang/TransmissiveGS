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
# The split-sum Fresnel look-up and the environment-map shading follow Ref-Gaussian
# (https://github.com/fudan-zvg/ref-gaussian).
#

"""Reflected radiance: reflection direction (Eq. 7), Fresnel term (Eq. 8) and the reflection image I_refl from the
environment map (Stage II, Eq. 10) or from the reflection light field (Stage III, Eq. 6)."""

import os

import numpy as np
import nvdiffrast.torch as dr
import torch

from utils.general_utils import safe_normalize

# Pre-integrated split-sum table: (n.v, roughness) -> (scale, bias) such that F = F0 * scale + bias
_LUT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "bsdf_256_256.bin")
FRESNEL_LUT = torch.from_numpy(np.fromfile(_LUT_PATH, dtype=np.float32).reshape(1, 256, 256, 2)).cuda()

# roughness used for the Fresnel term of the ideal specular reflection in Stage III
SPECULAR_ROUGHNESS = 0.0001

_pixel_directions_cache = {}


def camera_rays(camera):
    """Unit view directions (H, W, 3) from the camera centre through every pixel, and the camera centre (3,)."""
    H, W, K = camera.HWK
    R = camera.R.T   # camera.R stores the transposed rotation
    T = camera.T
    key = (H, W, K.tobytes())
    if key not in _pixel_directions_cache:
        i, j = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32), indexing='xy')
        xy1 = np.stack([i, j, np.ones_like(i)], axis=2)
        _pixel_directions_cache[key] = torch.tensor(np.dot(xy1, np.linalg.inv(K.astype(np.float32)).T)).cuda()
    pixel_camera = _pixel_directions_cache[key]

    rays_o = (-R.T @ T.unsqueeze(-1)).flatten()
    rays_d = (pixel_camera - T[None, None]).reshape(-1, 3) @ R - rays_o[None]
    rays_d = rays_d / torch.norm(rays_d, dim=1, keepdim=True)
    return rays_d.reshape(H, W, 3), rays_o


def reflect(w_o, normal):
    """Reflection direction w_r = 2 (n . w_o) n - w_o, where w_o points from the surface to the camera (Eq. 7)."""
    n_dot_v = torch.sum(w_o * normal, dim=-1, keepdim=True)
    return safe_normalize(2 * normal * n_dot_v - w_o), n_dot_v


def _fresnel_lut(n_dot_v, roughness):
    """(scale, bias) of the split-sum table, shape (1, M, 1, 2) for M query points."""
    uv = torch.cat([n_dot_v, roughness], -1).clamp(0, 1)
    return dr.texture(FRESNEL_LUT, uv.reshape(1, -1, 1, 2).contiguous(), filter_mode="linear", boundary_mode="clamp")


def shade_gaussians_with_envmap(envmap, gaussians, camera, chunk=4_000_000):
    """Stage II, forward shading: colour of every reflection Gaussian c_i = F_i * E(w_r,i) (Eq. 10).

    Returns the per-Gaussian colours (N, 3), Fresnel terms (N, 3) and visibility flags (N, 1)."""
    normals = gaussians.get_normal(camera.camera_center)
    _, rays_o = camera_rays(camera)
    w_o = safe_normalize(rays_o[None] - gaussians.get_xyz)
    visibility = ((w_o * normals).sum(dim=-1, keepdim=True) * gaussians.get_opacity > 0).float()
    w_r, n_dot_v = reflect(w_o, normals)
    roughness = gaussians.get_roughness

    fg = torch.cat([_fresnel_lut(n_dot_v[i:i + chunk], roughness[i:i + chunk])
                    for i in range(0, n_dot_v.shape[0], chunk)], dim=1).reshape(-1, 2)
    # NOTE: as in the Ref-Gaussian implementation that the paper results were produced with, the (scale, bias) pair
    # of the first Gaussian is applied to all Gaussians in this phase.
    fresnel = gaussians.get_f0 * fg[0][..., 0:1] + fg[0][..., 1:2]
    colors = envmap(w_r, roughness) * fresnel
    return colors, fresnel, visibility


def shade_pixels_with_envmap(envmap, camera, f0, normal, alpha, roughness):
    """Stage II, deferred shading: I_refl = F * E(w_r) per pixel. Inputs and outputs are (C, H, W) maps."""
    H, W, _ = camera.HWK
    f0, normal, alpha, roughness = (x.permute(1, 2, 0) for x in (f0, normal, alpha, roughness))
    rays_d, _ = camera_rays(camera)
    w_r, n_dot_v = reflect(-rays_d, normal)

    fg = _fresnel_lut(n_dot_v, roughness).reshape(H, W, 2)
    fresnel = (f0 * fg[..., 0:1] + fg[..., 1:2]) * alpha
    reflection = envmap(w_r, roughness) * alpha * fresnel
    return reflection.permute(2, 0, 1), fresnel.permute(2, 0, 1)


def shade_pixels_with_light_field(light_field, camera, f0, normal, depth, alpha, chunk=1_600_000):
    """Stage III: I_refl = F * Phi_refl(x_refl, w_r) per pixel (Eq. 6-8). Inputs and outputs are (C, H, W) maps.

    x_refl is the surface point of the reflection Gaussians obtained from the rendered depth."""
    H, W, _ = camera.HWK
    f0, normal, depth, alpha = (x.permute(1, 2, 0) for x in (f0, normal, depth, alpha))
    rays_d, rays_o = camera_rays(camera)
    rays_d = safe_normalize(rays_d)
    w_r, n_dot_v = reflect(-rays_d, normal)

    # Fresnel term of an ideal specular reflection (Eq. 8), evaluated with the split-sum table at ~zero roughness
    fg = _fresnel_lut(n_dot_v, torch.full_like(n_dot_v, SPECULAR_ROUGHNESS)).reshape(H, W, 2)
    fresnel = f0 * fg[..., 0:1] + fg[..., 1:2]

    x_refl = rays_o + rays_d * depth
    mask = torch.sum(torch.abs(normal), dim=-1) > 1e-6   # pixels covered by reflection Gaussians
    x_refl, w_r = x_refl[mask], w_r[mask]
    radiance = torch.cat([light_field(x_refl[i:i + chunk], w_r[i:i + chunk]) for i in range(0, x_refl.shape[0], chunk)],
                         dim=0) if x_refl.shape[0] > 0 else x_refl.new_zeros((0, 3))
    radiance_map = torch.zeros((H, W, 3), dtype=x_refl.dtype, device=normal.device)
    radiance_map[mask] = radiance

    fresnel = fresnel * alpha
    reflection = radiance_map * alpha * fresnel
    return reflection.permute(2, 0, 1), fresnel.permute(2, 0, 1)
