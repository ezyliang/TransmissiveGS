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

"""Command-line / YAML parameters."""

import os
import sys
from argparse import ArgumentParser, Namespace

import yaml


class GroupParams:
    pass


class ParamGroup:
    """Registers every attribute set in the subclass constructor as a command-line flag `--<name>`.

    A leading underscore additionally creates the one-letter shorthand `-<first letter>`. With `fill_none` all
    defaults are None, so that values that were not given on the command line can be taken from a saved config."""

    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = key.startswith("_")
            key = key.lstrip("_")
            flags = ["--" + key] + (["-" + key[0:1]] if shorthand else [])
            default = None if fill_none else value
            if type(value) == bool:
                group.add_argument(*flags, default=default, action="store_true")
            elif type(value) == list:
                group.add_argument(*flags, default=default, nargs="+")
            else:
                group.add_argument(*flags, default=default, type=type(value))

    def extract(self, args):
        group = GroupParams()
        for key, value in vars(args).items():
            if key in vars(self) or ("_" + key) in vars(self):
                setattr(group, key, value)
        return group


class ModelParams(ParamGroup):
    def __init__(self, parser, fill_none=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        # environment map E of Stage II: cube-map resolution and the roughness range of its pre-filtered mip levels
        self.envmap_resolution = 1024
        self.envmap_min_roughness = 0.015
        self.envmap_max_roughness = 0.3
        super().__init__(parser, "Loading Parameters", fill_none)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser, fill_none=False):
        self.depth_ratio = 0.0   # 0: expected depth, 1: median depth (2DGS)
        self.debug = False
        super().__init__(parser, "Pipeline Parameters", fill_none)


class OptimizationParams(ParamGroup):
    def __init__(self, parser, fill_none=False):
        # ---------------- three-stage schedule (paper Sec. 4.2-4.3) ----------------
        # Stage I   : iterations [1, stage1_until]               scattering Gaussians G_scat only
        # Stage II  : iterations (stage1_until, stage2_until]    reflection Gaussians G_refl, initialised from G_scat,
        #             supervised through the environment map E; G_scat frozen.
        #             (stage1_until, forward_shading_until]: E queried per Gaussian (forward shading, Eq. 10),
        #             (forward_shading_until, stage2_until]: E queried per pixel (deferred shading).
        # Stage III : iterations (stage2_until, iterations]      reflection light field Phi_refl; geometry of G_refl
        #             frozen, G_scat optimised jointly with Phi_refl.
        self.iterations = 30_000
        self.stage1_until = 10_000
        self.forward_shading_until = 15_000
        self.stage2_until = 18_000

        # ---------------- learning rates ----------------
        self.scat_position_lr_init = 0.00016
        self.scat_position_lr_final = 0.0000016
        self.refl_position_lr_init = 0.00016
        self.refl_position_lr_final = 0.0000016
        # the G_refl position learning rate follows the exponential decay evaluated at (iteration - offset), so that a
        # long Stage I (dome) does not leave G_refl with the final, smallest learning rate for all of Stage II
        self.refl_position_lr_offset = 0
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.reflectivity_lr = 0.005
        self.roughness_lr = 0.005
        self.f0_lr = 0.005
        self.envmap_lr = 0.01
        self.light_field_lr = 0.001

        # ---------------- initial attributes of the reflection Gaussians ----------------
        self.init_reflectivity = 0.01
        self.init_roughness = 0.1
        # G_refl is a copy of G_scat (paper Sec. 4.2), taken after this iteration of Stage I (0: at the end of
        # Stage I). Early in Stage I, G_scat still has Gaussians on the transmissive surfaces themselves; later it
        # prunes them in favour of the surfaces seen through the glass
        self.refl_clone_iter = 0

        # Stage III also freezes the opacity of G_refl. Otherwise the reflection light field can lower the opacity of
        # the Gaussians that close a transmissive surface and bring back the content behind it in the normals of G_refl
        self.refl_freeze_opacity = False

        # ---------------- losses (paper Eq. 13-16) ----------------
        self.lambda_dssim = 0.2
        self.lambda_normal_scat = 0.05
        self.scat_normal_from_iter = 5_000
        self.lambda_normal_refl = 0.1
        self.refl_normal_from_iter = 10_500
        # if > 0, L_n^refl is weighted in Stage II by the Stage I residual |I_GT - I_scat| that the scattering Gaussians
        # leave over all training views (0 below this threshold, 1 above twice the threshold), i.e. it only acts on
        # the surfaces where G_scat leaves a coherent residual
        self.refl_normal_residual_threshold = 0.0
        # that residual is extended in 3D to the Gaussians within this distance (fraction of the camera extent)
        self.refl_normal_residual_radius = 0.0
        # ... and whose own residual is at least this value
        self.refl_normal_residual_floor = 0.0
        # basin guidance: relative disparity gap above which a region of G_scat that is enclosed by a nearer rim
        # counts as seen through (or behind) the surface; it is then guided like a region of large residual and the
        # reflection Gaussians cloned there are not kept fixed (0: off)
        self.refl_basin_margin = 0.0
        # ... unless it is narrower than this fraction of the image width (gaps of a lattice or between branches)
        self.refl_basin_min_width = 0.0
        # ... or if it lies farther from the mean camera centre than this multiple of the camera extent (0: no limit).
        # Beyond the cameras lies the background, where the open space between buildings and trees is enclosed
        # like a pane; guiding it would switch the depth anchor off around the silhouette of the object
        self.refl_basin_radius = 0.0
        # weight of L_n^refl where the residual is below the threshold (the weight above it is 1)
        self.refl_normal_weight_outside = 0.0
        # weight of the smoothness (total variation) of the normal map of G_refl in the basins (without basin guidance:
        # where the residual is above the threshold): closes the parts of a transmissive surface that leave no
        # photometric evidence of their own
        self.lambda_smooth_refl = 0.0
        # ... in the whole guided region (residual above the threshold or basin) instead of the basins only
        self.refl_smooth_guide = False
        # weight of the depth anchor: where the residual is below the threshold G_refl must not lie in front of G_scat,
        # which keeps G_refl inside the visual hull of the residual-guided region
        self.lambda_anchor_refl = 0.0
        # weight of the rim anchor (needs the basin guidance), which spans the panes between their frames: inside the
        # guided region G_refl must not lie behind G_scat, and outside the basins (the frames) not in front of it
        # either. The smoothness then acts inside every basin only, not across the frames
        self.lambda_rim_refl = 0.0
        # width (x the image width) of the band next to the basins where G_refl may still lie in front of G_scat: at
        # the occluding edge of a frame the rendered depth of G_scat blends the frame with what lies behind the pane
        self.refl_rim_gap = 0.0
        # weight of the first half of the rim anchor alone: inside the guided region G_refl must not lie behind G_scat
        self.lambda_floor_refl = 0.0
        # weight of the piecewise planarity of G_refl in the guided region: L1 norm of the second differences of its
        # disparity (zero on a plane) on refl_curv_scales octaves of an image pyramid. It removes the pits that G_refl
        # inherits from G_scat below glossy surfaces and behind panes and keeps the creases between the panels
        self.lambda_curv_refl = 0.0
        self.refl_curv_scales = 6
        # relative second differences above this value are truncated (occluding edges are not bridged; 0: off)
        self.refl_curv_max = 0.4
        # the reflection Gaussians cloned from scattering Gaussians whose residual is below this value keep the
        # geometry of G_scat (0: none). They lie on diffuse surfaces, where R -> 0 and nothing supervises G_refl
        self.refl_fix_residual_below = 0.0
        # ... and, if set, also their initial reflectivity (R ~ 0): G_scat already explains these surfaces, so that
        # the reflection light field cannot take over their texture in Stage III
        self.refl_fix_reflectivity = False
        # high-frequency loss, active in Stage III; its threshold starts at hf_init_threshold and is set every
        # hf_update_interval iterations to hf_threshold_mult x the mean colour loss L_c of the last interval
        self.lambda_hf = 5.0
        self.hf_init_threshold = 0.08
        self.hf_threshold_mult = 1.3
        self.hf_update_interval = 1_000

        # ---------------- adaptive density control of the scattering Gaussians (3DGS) ----------------
        self.percent_dense = 0.01
        self.scat_densify_from_iter = 500
        self.scat_densify_until_iter = 10_000
        self.scat_densification_interval = 100
        self.scat_opacity_reset_interval = 3_000
        self.scat_densify_grad_threshold = 0.0002
        self.scat_prune_opacity_threshold = 0.05
        self.scat_max_num = 30_000_000

        # ---------------- adaptive density control of the reflection Gaussians (Stage II) ----------------
        self.refl_densify_from_iter = 10_500
        self.refl_densify_until_iter = 15_000
        self.refl_densification_interval = 500
        self.refl_densify_grad_threshold = 0.0002
        self.refl_prune_opacity_threshold = 0.05
        # normal propagation (Ref-Gaussian): every normal_propagation_interval iterations the opacities are raised to
        # >= 0.9 and frozen, and the specular Gaussians (r >= enlarge_reflectivity_threshold, roughness <=
        # enlarge_roughness_threshold) are enlarged by enlarge_scale; the opacity learning rate is restored every
        # opacity_restore_interval iterations
        self.normal_propagation_interval = 1_000
        self.opacity_restore_interval = 200
        self.enlarge_scale = 1.5
        self.enlarge_reflectivity_threshold = 0.2
        self.enlarge_roughness_threshold = 0.01

        # ---------------- TSDF mesh extraction of the reflection Gaussians ----------------
        self.mesh_res = 512
        self.num_cluster = 1
        super().__init__(parser, "Optimization Parameters", fill_none)


def parse_with_config(parser: ArgumentParser, argv=None):
    """Parse the command line. `--config <yaml>` sets parameter values; explicit command-line flags win."""
    argv = sys.argv[1:] if argv is None else argv
    pre = ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    known, _ = pre.parse_known_args(argv)
    parser.add_argument("--config", type=str, default=None, help="YAML file with parameter values")
    if known.config:
        with open(known.config) as f:
            cfg = yaml.safe_load(f) or {}
        valid = {a.dest for a in parser._actions}
        unknown = sorted(set(cfg) - valid)
        if unknown:
            raise ValueError(f"unknown keys in {known.config}: {unknown}")
        parser.set_defaults(**cfg)
    return parser.parse_args(argv)


def get_combined_args(parser: ArgumentParser):
    """Command-line arguments merged over the `cfg_args` saved in the model folder by train.py."""
    args_cmdline = parser.parse_args(sys.argv[1:])
    cfg_path = os.path.join(args_cmdline.model_path, "cfg_args")
    print("Looking for config file in", cfg_path)
    with open(cfg_path) as cfg_file:
        args_cfgfile = eval(cfg_file.read())
    merged_dict = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v is not None or k not in merged_dict:
            merged_dict[k] = v
    return Namespace(**merged_dict)
