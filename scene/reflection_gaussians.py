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
# The normal-propagation operations follow Ref-Gaussian (https://github.com/fudan-zvg/ref-gaussian) and
# GaussianShader (https://github.com/Asparagus15/GaussianShader).
#

"""Reflection Gaussians G_refl (paper Sec. 4.1)."""

import torch

from scene.gaussian_model import GaussianModel
from utils.general_utils import inverse_sigmoid


class ReflectionGaussians(GaussianModel):
    """2D Gaussians that model the reflective surfaces, including the transmissive surfaces themselves.

    Besides the 2DGS geometry each Gaussian carries
      * a reflectivity coefficient r (rasterised to the reflectivity map R of Eq. 5),
      * a Fresnel vector f0 (rasterised to the Fresnel coefficient map F0 of Eq. 8),
      * a roughness, used only in Stage II to select the pre-filtered level of the environment map
        (in Stage III the reflection is treated as ideal specular).
    They carry no colour of their own: their radiance comes from the environment map (Stage II) or from the
    reflection light field (Stage III)."""

    ATTRIBUTES = ("xyz", "opacity", "scaling", "rotation", "reflectivity", "roughness", "f0")

    def __init__(self):
        super().__init__(group_prefix="refl.")

    @property
    def get_reflectivity(self):
        return torch.sigmoid(self._reflectivity)

    @property
    def get_roughness(self):
        return torch.sigmoid(self._roughness)

    @property
    def get_f0(self):
        return torch.sigmoid(self._f0)

    def init_from_scattering(self, geometry, init_reflectivity, init_roughness):
        """Start of Stage II: G_refl is initialised as a copy of G_scat (paper Sec. 4.2).

        `geometry` = (position, opacity, scale, rotation) of G_scat, see GaussianModel.capture_geometry; r and the
        roughness get constant initial values and f0 is set to 0.5 with a small random perturbation."""
        self._init_geometry(*geometry, init_reflectivity, init_roughness)

    def _init_geometry(self, xyz, opacity, scaling, rotation, init_reflectivity, init_roughness):
        n = xyz.shape[0]
        self.replace_params({
            "xyz": xyz,
            "opacity": opacity,
            "scaling": scaling,
            "rotation": rotation,
            "reflectivity": inverse_sigmoid(torch.full((n, 1), init_reflectivity, device="cuda")),
            "roughness": inverse_sigmoid(torch.full((n, 1), init_roughness, device="cuda")),
            "f0": inverse_sigmoid(torch.clamp(0.5 + (torch.rand((n, 3), device="cuda") - 0.5) * 0.05, 0.0, 1.0)),
        })

    # ------------------------------------------------------------------------------------------ normal propagation
    def raise_opacity(self, min_opacity=0.9):
        """Raise every opacity below `min_opacity` to `min_opacity`.

        Together with a temporarily frozen opacity this lets well-oriented normals of strongly reflective
        Gaussians propagate to their neighbours (normal propagation of Ref-Gaussian / GaussianShader)."""
        opacity = self.get_opacity
        keep = (opacity > min_opacity).flatten()
        if self.fixed is not None:
            keep = keep | self.fixed
        opacities_new = torch.ones_like(opacity) * inverse_sigmoid(torch.tensor([min_opacity]).cuda())
        opacities_new[keep] = self._opacity[keep]
        self.replace_tensor_in_optimizer(opacities_new, "opacity")

    def enlarge_specular_scales(self, factor, reflectivity_threshold, roughness_threshold):
        """Enlarge (x `factor`) the Gaussians with r >= reflectivity_threshold and roughness <= roughness_threshold."""
        keep = torch.logical_or(self.get_reflectivity.flatten() < reflectivity_threshold,
                                self.get_roughness.flatten() > roughness_threshold)
        if self.fixed is not None:
            keep = keep | self.fixed
        scales_new = torch.log(self.get_scaling * factor)
        scales_new[keep] = self._scaling[keep]
        self.replace_tensor_in_optimizer(scales_new, "scaling")
