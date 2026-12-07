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
# Derived from 3D Gaussian Splatting, Copyright (C) 2023, Inria, GRAPHDECO research group
# (https://team.inria.fr/graphdeco), distributed under the same license terms.
#

"""Training / test camera with its ground-truth image."""

import torch

from utils.graphics_utils import get_world2view, get_projection_matrix


class Camera:
    """Pinhole camera.

    R is the camera-to-world rotation (i.e. the transposed world-to-camera rotation, as in 3DGS) and T the
    world-to-camera translation. HWK = (height, width, 3x3 intrinsics) is used to cast per-pixel rays."""

    def __init__(self, uid, R, T, FoVx, FoVy, K, image, image_name, data_device="cuda"):
        self.uid = uid
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device")
            self.data_device = torch.device("cuda")

        self.original_image = image.clamp(0.0, 1.0).to(self.data_device)
        self.image_height = self.original_image.shape[1]
        self.image_width = self.original_image.shape[2]
        self.HWK = (self.image_height, self.image_width, K)

        self.znear = 0.01
        self.zfar = 100.0
        self.world_view_transform = torch.tensor(get_world2view(R, T)).transpose(0, 1).cuda()
        self.projection_matrix = get_projection_matrix(self.znear, self.zfar, self.image_height, self.image_width,
                                                       K).transpose(0, 1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(
            self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        self.R = torch.tensor(R, dtype=torch.float32, device='cuda')
        self.T = torch.tensor(T, dtype=torch.float32, device='cuda')
