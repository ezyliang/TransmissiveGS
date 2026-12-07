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
# Derived from 2D Gaussian Splatting (https://github.com/hbb1/2d-gaussian-splatting),
# Copyright (C) 2024, ShanghaiTech, SVIP research group, distributed under the same license terms.
#

"""Back-projection of rendered depth maps and depth-derived normals (the n_hat of the normal consistency loss)."""

import torch


def depths_to_points(view, depthmap):
    """World-space points (H*W, 3) of the pixels of `view` at the depths `depthmap` (1, H, W)."""
    c2w = (view.world_view_transform.T).inverse()
    W, H = view.image_width, view.image_height
    ndc2pix = torch.tensor([
        [W / 2, 0, 0, W / 2],
        [0, H / 2, 0, H / 2],
        [0, 0, 0, 1]]).float().cuda().T
    projection_matrix = c2w.T @ view.full_proj_transform
    intrins = (projection_matrix @ ndc2pix)[:3, :3].T

    grid_x, grid_y = torch.meshgrid(torch.arange(W, device='cuda').float(), torch.arange(H, device='cuda').float(),
                                    indexing='xy')
    points = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1).reshape(-1, 3)
    rays_d = points @ intrins.inverse().T @ c2w[:3, :3].T
    rays_o = c2w[:3, 3]
    return depthmap.reshape(-1, 1) * rays_d + rays_o


def depth_to_normal(view, depth):
    """Normal map (H, W, 3) from finite differences of the back-projected depth map (1, H, W)."""
    points = depths_to_points(view, depth).reshape(*depth.shape[1:], 3)
    output = torch.zeros_like(points)
    dx = torch.cat([points[2:, 1:-1] - points[:-2, 1:-1]], dim=0)
    dy = torch.cat([points[1:-1, 2:] - points[1:-1, :-2]], dim=1)
    normal_map = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    output[1:-1, 1:-1, :] = normal_map
    return output
