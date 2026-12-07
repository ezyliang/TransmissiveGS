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
# Derived from 2D Gaussian Splatting (https://github.com/hbb1/2d-gaussian-splatting) and 3D Gaussian Splatting,
# Copyright (C) 2023, Inria, GRAPHDECO research group (https://team.inria.fr/graphdeco),
# distributed under the same license terms.
#

"""Rasterisation of one set of 2D Gaussians (paper Eq. 1-4) with the diff-surfel-rasterization CUDA kernels."""

import math

import torch
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from utils.point_utils import depth_to_normal


def rasterize(camera, gaussians, pipe, shs=None, colors_precomp=None, features=None):
    """Alpha-blend colours (SH or precomputed) and per-Gaussian `features` of a set of 2D Gaussians.

    Returns a dict with
      image         : (3, H, W) blended colour over a black background (i.e. premultiplied by alpha),
      features      : (C, H, W) blended features (if `features` is given),
      alpha         : (1, H, W) accumulated opacity,
      normal        : (3, H, W) alpha-blended world-space normals n (not normalised),
      depth_normal  : (3, H, W) normals n_hat from finite differences of the rendered depth, weighted by alpha,
      depth         : (1, H, W) surface depth,
      distortion    : (1, H, W) 2DGS depth distortion,
      viewspace_points, visibility_filter, radii : screen-space statistics used by the densification."""
    viewspace_points = torch.zeros_like(gaussians.get_xyz, dtype=gaussians.get_xyz.dtype, requires_grad=True,
                                        device="cuda") + 0
    try:
        viewspace_points.retain_grad()
    except Exception:
        pass

    raster_settings = GaussianRasterizationSettings(
        image_height=int(camera.image_height),
        image_width=int(camera.image_width),
        tanfovx=math.tan(camera.FoVx * 0.5),
        tanfovy=math.tan(camera.FoVy * 0.5),
        bg=torch.zeros(3, device="cuda"),
        scale_modifier=1.0,
        viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform,
        sh_degree=gaussians.active_sh_degree,
        campos=camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    _, image, blended_features, radii, allmap = rasterizer(
        means3D=gaussians.get_xyz, means2D=viewspace_points, opacities=gaussians.get_opacity, shs=shs,
        colors_precomp=colors_precomp, features=features, scales=gaussians.get_scaling,
        rotations=gaussians.get_rotation)

    # allmap channels: 0 expected depth (alpha-weighted), 1 alpha, 2-4 view-space normal, 5 median depth, 6 distortion
    alpha = allmap[1:2]
    normal = (allmap[2:5].permute(1, 2, 0) @ (camera.world_view_transform[:3, :3].T)).permute(2, 0, 1)
    depth_median = torch.nan_to_num(allmap[5:6], 0, 0)
    depth_expected = torch.nan_to_num(allmap[0:1] / alpha, 0, 0)
    depth = depth_expected * (1 - pipe.depth_ratio) + pipe.depth_ratio * depth_median
    # the rendered normal is not normalised, so the depth-derived normal is weighted by alpha as well
    depth_normal = depth_to_normal(camera, depth).permute(2, 0, 1) * alpha.detach()

    return {"image": image,
            "features": blended_features,
            "alpha": alpha,
            "normal": normal,
            "depth_normal": depth_normal,
            "depth": depth,
            "distortion": allmap[6:7],
            "viewspace_points": viewspace_points,
            "visibility_filter": radii > 0,
            "radii": radii}
