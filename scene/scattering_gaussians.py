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

"""Scattering Gaussians G_scat (paper Sec. 4.1)."""

import numpy as np
import torch
from simple_knn._C import distCUDA2

from scene.gaussian_model import GaussianModel
from utils.general_utils import inverse_sigmoid
from utils.graphics_utils import BasicPointCloud
from utils.sh_utils import RGB2SH


class ScatteringGaussians(GaussianModel):
    """2D Gaussians with spherical-harmonics colour c that represent the multi-view consistent content seen through
    or around the transmissive surfaces. Rasterising them gives the scattering image I_scat."""

    ATTRIBUTES = ("xyz", "features_dc", "features_rest", "opacity", "scaling", "rotation")

    def __init__(self, sh_degree: int):
        super().__init__(group_prefix="scat.")
        self.max_sh_degree = sh_degree
        self.active_sh_degree = 0

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    def oneup_sh_degree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd: BasicPointCloud):
        """Initialise one Gaussian per point: SH DC from the point colour, isotropic scale from the distance to the
        three nearest neighbours, random rotation and opacity 0.1."""
        points = torch.tensor(np.asarray(pcd.points)).float().cuda()
        colors = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((colors.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0] = colors
        print("Number of points at initialisation : ", points.shape[0])

        dist2 = torch.clamp_min(distCUDA2(points), 0.0000001)
        self._xyz = points
        self._features_dc = features[:, :, 0:1].transpose(1, 2).contiguous()
        self._features_rest = features[:, :, 1:].transpose(1, 2).contiguous()
        self._scaling = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 2)
        self._rotation = torch.rand((points.shape[0], 4), device="cuda")
        self._opacity = inverse_sigmoid(0.1 * torch.ones((points.shape[0], 1), dtype=torch.float, device="cuda"))
        for name in self.ATTRIBUTES:
            setattr(self, "_" + name, torch.nn.Parameter(getattr(self, "_" + name).requires_grad_(True)))
        self.reset_densification_stats()

    def reset_opacity(self):
        """Clamp all opacities to at most 0.01 (periodic opacity reset of 3DGS)."""
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity) * 0.01))
        self.replace_tensor_in_optimizer(opacities_new, "opacity")

    def _from_ply_array(self, name, array):
        tensor = super()._from_ply_array(name, array)
        if name.startswith("features"):
            tensor = tensor.reshape(tensor.shape[0], 3, -1).transpose(1, 2).contiguous()
        return tensor

    def load_ply(self, path):
        super().load_ply(path)
        self.active_sh_degree = self.max_sh_degree
