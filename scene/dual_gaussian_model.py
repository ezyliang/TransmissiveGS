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

"""Dual-Gaussian scene representation (paper Sec. 4.1) and its three-stage optimisation schedule (Sec. 4.2-4.3)."""

import os

import torch

from scene.environment_map import EnvironmentMap
from scene.reflection_gaussians import ReflectionGaussians
from scene.reflection_light_field import ReflectionLightField
from scene.scattering_gaussians import ScatteringGaussians
from utils.general_utils import get_expon_lr_func
from utils.graphics_utils import BasicPointCloud


class DualGaussianModel:
    """Scattering Gaussians G_scat, reflection Gaussians G_refl and the sources of reflected radiance.

    * `envmap_forward`  : environment map E queried per Gaussian (forward shading, Eq. 10), first part of Stage II.
    * `envmap_deferred` : environment map E queried per pixel (deferred shading), second part of Stage II.
    * `light_field`     : reflection light field Phi_refl, created at the start of Stage III.

    All learnable parameters are optimised by one Adam optimizer. Stages are switched by changing learning rates:
      Stage I   : only G_scat is optimised (G_refl does not exist yet);
      Stage II  : G_refl is initialised from G_scat; G_scat is frozen (learning rate 0);
      Stage III : the geometry (position, scale, rotation; with refl_freeze_opacity also the opacity) of G_refl is
                  frozen, G_scat is optimised again jointly with Phi_refl."""

    def __init__(self, sh_degree: int):
        self.scattering = ScatteringGaussians(sh_degree)
        self.reflection = ReflectionGaussians()
        self.envmap_forward = None
        self.envmap_deferred = None
        self.light_field = None
        self.scattering_residual = None   # (N, 1) per-Gaussian Stage I residual of G_scat, Stage II only
        self.refl_init_geometry = None    # geometry of G_scat at iteration refl_clone_iter of Stage I
        self.optimizer = None
        self.spatial_lr_scale = 1.0
        self.scat_xyz_scheduler = None
        self.refl_xyz_scheduler = None

    def _new_envmap(self, args):
        return EnvironmentMap(resolution=args.envmap_resolution, min_roughness=args.envmap_min_roughness,
                              max_roughness=args.envmap_max_roughness)

    def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float, args):
        """Initialise G_scat from the input point cloud and create the two environment maps."""
        self.spatial_lr_scale = spatial_lr_scale
        self.scattering.create_from_pcd(pcd)
        self.envmap_forward = self._new_envmap(args)
        self.envmap_deferred = self._new_envmap(args)

    # ------------------------------------------------------------------------------------------ optimisation
    def _scattering_lrs(self, opt, xyz_lr):
        return {"xyz": xyz_lr, "features_dc": opt.feature_lr, "features_rest": opt.feature_lr / 20.0,
                "opacity": opt.opacity_lr, "scaling": opt.scaling_lr, "rotation": opt.rotation_lr}

    def training_setup(self, opt):
        self.scattering.percent_dense = opt.percent_dense
        self.reflection.percent_dense = opt.percent_dense
        # G_refl is empty until it is initialised from G_scat at the start of Stage II
        empty = lambda c: torch.nn.Parameter(torch.zeros((0, c), device="cuda").requires_grad_(True))
        self.reflection._set_params({"xyz": empty(3), "opacity": empty(1), "scaling": empty(2), "rotation": empty(4),
                                     "reflectivity": empty(1), "roughness": empty(1), "f0": empty(3)})
        self.reflection.reset_densification_stats()
        self.scattering.reset_densification_stats()

        groups = self.scattering.param_groups(
            self._scattering_lrs(opt, opt.scat_position_lr_init * self.spatial_lr_scale))
        groups += self.reflection.param_groups({
            "xyz": opt.refl_position_lr_init * self.spatial_lr_scale, "opacity": opt.opacity_lr,
            "scaling": opt.scaling_lr, "rotation": opt.rotation_lr, "reflectivity": opt.reflectivity_lr,
            "roughness": opt.roughness_lr, "f0": opt.f0_lr})
        groups += [{'params': self.envmap_forward.parameters(), 'lr': opt.envmap_lr, "name": "envmap_forward"},
                   {'params': self.envmap_deferred.parameters(), 'lr': opt.envmap_lr, "name": "envmap_deferred"}]
        self.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1e-15)
        self.scattering.optimizer = self.optimizer
        self.reflection.optimizer = self.optimizer

        self.scat_xyz_scheduler = get_expon_lr_func(lr_init=opt.scat_position_lr_init * self.spatial_lr_scale,
                                                    lr_final=opt.scat_position_lr_final * self.spatial_lr_scale,
                                                    lr_delay_mult=opt.position_lr_delay_mult,
                                                    max_steps=opt.position_lr_max_steps)
        self.refl_xyz_scheduler = get_expon_lr_func(lr_init=opt.refl_position_lr_init * self.spatial_lr_scale,
                                                    lr_final=opt.refl_position_lr_final * self.spatial_lr_scale,
                                                    lr_delay_mult=opt.position_lr_delay_mult,
                                                    max_steps=opt.position_lr_max_steps)

    def update_learning_rate(self, iteration, opt):
        """Exponential decay of the position learning rate of the set that is currently being optimised."""
        if iteration <= opt.stage1_until:
            self.scattering.set_learning_rate(("xyz",), self.scat_xyz_scheduler(iteration))
        elif iteration <= opt.stage2_until:
            self.reflection.set_learning_rate(
                ("xyz",), self.refl_xyz_scheduler(max(iteration - opt.refl_position_lr_offset, 0)))

    def start_stage2(self, opt):
        """Stage II: initialise G_refl as a copy of G_scat (the one captured at iteration refl_clone_iter of
        Stage I if there is one, the converged one otherwise) and freeze G_scat."""
        geometry = self.refl_init_geometry or self.scattering.capture_geometry()
        self.reflection.init_from_scattering(geometry, opt.init_reflectivity, opt.init_roughness)
        self.refl_init_geometry = None
        self.scattering.set_learning_rate(self.scattering.ATTRIBUTES, 0.0)

    def start_stage3(self, iteration, opt, translation, scale):
        """Stage III: unfreeze G_scat, freeze the geometry of G_refl and create the reflection light field.

        `translation` / `scale` normalise the surface positions x_refl to [-1, 1] for Phi_refl."""
        for name, lr in self._scattering_lrs(opt, self.scat_xyz_scheduler(iteration)).items():
            self.scattering.set_learning_rate((name,), lr)
        self.reflection.set_learning_rate(
            ("xyz", "scaling", "rotation") + (("opacity",) if opt.refl_freeze_opacity else ()), 0.0)
        self.scattering_residual = None
        self.light_field = ReflectionLightField(translation, scale).cuda()
        self.optimizer.add_param_group({'params': self.light_field.parameters(), 'lr': opt.light_field_lr,
                                        'name': 'light_field'})

    # ------------------------------------------------------------------------------------------ I/O
    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.scattering.save_ply(os.path.join(folder, "scattering_gaussians.ply"))
        self.reflection.save_ply(os.path.join(folder, "reflection_gaussians.ply"))
        torch.save(self.envmap_forward.state_dict(), os.path.join(folder, "envmap_forward.pth"))
        torch.save(self.envmap_deferred.state_dict(), os.path.join(folder, "envmap_deferred.pth"))
        if self.light_field is not None:
            torch.save(self.light_field.state_dict(), os.path.join(folder, "reflection_light_field.pth"))

    def load(self, folder, args):
        self.scattering.load_ply(os.path.join(folder, "scattering_gaussians.ply"))
        self.reflection.load_ply(os.path.join(folder, "reflection_gaussians.ply"))
        self.envmap_forward = self._new_envmap(args)
        self.envmap_deferred = self._new_envmap(args)
        self.envmap_forward.load_state_dict(torch.load(os.path.join(folder, "envmap_forward.pth")))
        self.envmap_deferred.load_state_dict(torch.load(os.path.join(folder, "envmap_deferred.pth")))
        self.envmap_forward.build_mips()
        self.envmap_deferred.build_mips()
        light_field_path = os.path.join(folder, "reflection_light_field.pth")
        if os.path.exists(light_field_path):
            state = torch.load(light_field_path)
            self.light_field = ReflectionLightField(state["translation"], state["scale"]).cuda()
            self.light_field.load_state_dict(state)
            self.light_field.eval()
