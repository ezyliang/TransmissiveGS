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
# The training-loop structure follows 3D Gaussian Splatting, Copyright (C) 2023, Inria, GRAPHDECO research group
# (https://team.inria.fr/graphdeco), distributed under the same license terms.
#

"""Three-stage training of TransmissiveGS (paper Sec. 4.2-4.4).

    python train.py --config configs/bookshelf.yaml -s data/blender_far_field/bookshelf -m output/bookshelf
"""

import os
from argparse import ArgumentParser, Namespace
from datetime import datetime
from random import randint

import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, OptimizationParams, parse_with_config
from renderer import ShadingMode, render, scattering_basin, scattering_residual, shading_mode_at
from scene import Scene
from scene.dual_gaussian_model import DualGaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import AdaptiveThreshold, l1_loss, training_loss
from utils.mesh_utils import extract_mesh_tsdf

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def check_schedule(opt):
    assert opt.stage1_until < opt.forward_shading_until <= opt.stage2_until < opt.iterations, \
        "expected stage1_until < forward_shading_until <= stage2_until < iterations"
    assert 0 <= opt.refl_clone_iter <= opt.stage1_until, "G_refl is cloned from G_scat during Stage I"
    assert opt.refl_fix_residual_below <= 0 or (opt.refl_normal_residual_threshold > 0 and opt.refl_clone_iter == 0), \
        "refl_fix_residual_below needs the residual of the scattering Gaussians that G_refl is cloned from"
    assert opt.refl_basin_margin <= 0 or opt.refl_clone_iter == 0, \
        "refl_basin_margin needs the scattering Gaussians that G_refl is cloned from"
    assert (opt.lambda_smooth_refl <= 0 and opt.lambda_anchor_refl <= 0 and opt.refl_basin_margin <= 0
            and opt.lambda_floor_refl <= 0 and opt.lambda_curv_refl <= 0) \
        or opt.refl_normal_residual_threshold > 0, \
        "lambda_smooth_refl, lambda_anchor_refl, lambda_floor_refl, lambda_curv_refl and refl_basin_margin extend " \
        "the residual guidance (refl_normal_residual_threshold)"
    assert opt.lambda_rim_refl <= 0 or opt.refl_basin_margin > 0, "lambda_rim_refl needs the basins (refl_basin_margin)"
    assert opt.refl_normal_from_iter >= opt.stage1_until, "L_n^refl needs the reflection Gaussians (Stage II)"
    assert opt.stage1_until <= opt.refl_densify_from_iter and opt.refl_densify_until_iter <= opt.stage2_until, \
        "the reflection Gaussians are densified in Stage II"


def reflection_mesh(scene, model, pipe, background, mode, opt, path):
    """TSDF mesh of the reflection Gaussians, fused from the depth of G_refl and the rendered colour."""
    def render_fn(camera):
        pkg = render(camera, model, pipe, background, mode)
        return pkg["render"], pkg["refl_depth"]

    mesh = extract_mesh_tsdf(scene.get_train_cameras(), render_fn, mesh_res=opt.mesh_res, num_cluster=opt.num_cluster)
    o3d.io.write_triangle_mesh(path, mesh)
    print(f"Saved mesh to {path}")
    return mesh


def light_field_normalization(mesh):
    """Translation and scale that map the bounding box of `mesh` to [-1, 1] (longest side) around the origin."""
    vertices = np.asarray(mesh.vertices)
    min_coords, max_coords = vertices.min(axis=0), vertices.max(axis=0)
    translation = -(max_coords + min_coords) / 2
    max_extent = np.max(max_coords - min_coords)
    scale = 2.0 / max_extent if max_extent > 0 else 1.0
    print(f"Reflection light field normalisation: translation {translation}, scale {scale:.6f}")
    return translation, scale


def start_stage2(model, scene, opt, pipe, background):
    """Stage II: initialise G_refl from G_scat and compute the guides of the reflection Gaussians.

    The guides are the Stage I residual of the scattering Gaussians and, optionally, their basin score. With
    `refl_fix_residual_below` the reflection Gaussians of small residual (outside the basins) keep the geometry of
    G_scat."""
    model.start_stage2(opt)
    if opt.refl_normal_residual_threshold <= 0:
        return
    cameras = scene.get_train_cameras()
    guides = scattering_residual(cameras, model, pipe, background,
                                 opt.refl_normal_residual_radius * scene.cameras_extent,
                                 opt.refl_normal_residual_floor)
    if opt.refl_basin_margin > 0:
        basin = scattering_basin(cameras, model, pipe, opt.refl_basin_margin, opt.refl_basin_min_width)
        if opt.refl_basin_radius > 0:   # beyond the cameras lies the background: a basin there is open space, not a pane
            centre = torch.stack([camera.camera_center for camera in cameras]).mean(dim=0)
            distance = (model.scattering.get_xyz.detach() - centre).norm(dim=1, keepdim=True)
            basin = basin * (distance < opt.refl_basin_radius * scene.cameras_extent)
        guides = torch.cat((guides, basin), dim=1)
    model.scattering_residual = guides
    if opt.refl_fix_residual_below > 0:   # explained by G_scat: small residual, not in a basin
        model.reflection.fixed = (guides[:, 0] < opt.refl_fix_residual_below) & (guides[:, 1:] < 0.5).all(dim=1)
        print(f"{int(model.reflection.fixed.sum())} reflection Gaussians keep the geometry of G_scat")


def training(dataset, opt, pipe, args):
    check_schedule(opt)
    tb_writer = prepare_output_and_logger(args)
    model = DualGaussianModel(dataset.sh_degree)
    scene = Scene(dataset, model)
    model.training_setup(opt)
    scattering, reflection = model.scattering, model.reflection

    background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    hf_threshold = AdaptiveThreshold(opt.hf_init_threshold, opt.hf_threshold_mult, opt.hf_update_interval)
    vis_camera = scene.get_train_cameras()[0]
    light_field_norm = None

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)
    viewpoint_stack = None
    ema_loss, ema_psnr = 0.0, 0.0
    log_sums = {}
    progress_bar = tqdm(range(1, opt.iterations + 1), desc="Training progress")

    for iteration in range(1, opt.iterations + 1):
        iter_start.record()

        # ---------------- stage transitions ----------------
        if iteration == opt.stage1_until + 1:
            print(f"\n[ITER {iteration}] Stage II")
            start_stage2(model, scene, opt, pipe, background)
            print(f"{reflection.num_points} reflection Gaussians cloned from the scattering Gaussians"
                  + (f" of iteration {opt.refl_clone_iter}" if opt.refl_clone_iter else ""))
        if iteration == opt.stage2_until + 1:
            print(f"\n[ITER {iteration}] Stage III: reflection light field")
            model.start_stage3(iteration, opt, *light_field_norm)

        model.update_learning_rate(iteration, opt)
        if iteration <= opt.stage1_until and iteration % 1000 == 0:
            scattering.oneup_sh_degree()

        mode = shading_mode_at(iteration, opt)
        if mode == ShadingMode.FORWARD_ENVMAP:
            model.envmap_forward.build_mips()
        elif mode == ShadingMode.DEFERRED_ENVMAP:
            model.envmap_deferred.build_mips()

        # ---------------- forward / backward ----------------
        if not viewpoint_stack:
            viewpoint_stack = scene.get_train_cameras().copy()
        camera = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
        render_pkg = render(camera, model, pipe, background, mode)
        loss, logs = training_loss(render_pkg, camera.original_image.cuda(), opt, iteration, hf_threshold.value)
        loss.backward()
        iter_end.record()

        with torch.no_grad():
            if hf_threshold.update(iteration, logs["loss_c"]) and tb_writer:
                tb_writer.add_scalar("train/hf_threshold", hf_threshold.value, iteration)

            ema_loss = 0.4 * logs["loss"] + 0.6 * ema_loss
            ema_psnr = 0.4 * logs["psnr"] + 0.6 * ema_psnr
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss:.5f}", "PSNR": f"{ema_psnr:.2f}",
                                          "Scat": scattering.num_points, "Refl": reflection.num_points})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # training scalars are averaged over `log_interval` iterations: writing every iteration stalls the
            # loop on slow (e.g. network) file systems, because the event file is reopened for each scalar
            iter_end.synchronize()
            logs["iter_time"] = iter_start.elapsed_time(iter_end)
            for key, value in logs.items():
                log_sums[key] = log_sums.get(key, 0.0) + value
            if tb_writer and iteration % args.log_interval == 0:
                for key, value in log_sums.items():
                    tb_writer.add_scalar(f"train/{key}", value / args.log_interval, iteration)
                tb_writer.add_scalar("train/num_scattering", scattering.num_points, iteration)
                tb_writer.add_scalar("train/num_reflection", reflection.num_points, iteration)
            if iteration % args.log_interval == 0:
                log_sums = {}

            if iteration in args.test_iterations:
                evaluate(tb_writer, iteration, scene, model, pipe, background, mode)
            if args.vis_interval > 0 and iteration % args.vis_interval == 0:
                save_visualization(args.model_path, iteration, vis_camera, model, pipe, background, mode)
            if iteration in args.save_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)

            # ---------------- adaptive density control of G_refl (Stage II) ----------------
            if opt.refl_densify_from_iter < iteration < opt.refl_densify_until_iter:
                reflection.add_densification_stats(render_pkg["refl_viewspace_points"],
                                                   render_pkg["refl_visibility_filter"], render_pkg["refl_radii"])
                if iteration % opt.refl_densification_interval == 0:
                    reflection.densify_and_prune(opt.refl_densify_grad_threshold, opt.refl_prune_opacity_threshold,
                                                 scene.cameras_extent, 20)
                if iteration % opt.opacity_restore_interval == 0:
                    reflection.set_learning_rate(("opacity",), opt.opacity_lr)
                if iteration % opt.normal_propagation_interval == 0:
                    reflection.raise_opacity(0.9)
                    reflection.set_learning_rate(("opacity",), 0.0)
                    reflection.enlarge_specular_scales(opt.enlarge_scale, opt.enlarge_reflectivity_threshold,
                                                       opt.enlarge_roughness_threshold)

            # ---------------- TSDF mesh of G_refl: normalisation of Phi_refl and final reconstruction ----------------
            if iteration == opt.stage2_until or iteration == opt.iterations:
                mesh = reflection_mesh(scene, model, pipe, background, mode, opt,
                                       os.path.join(args.model_path, "mesh", f"reflection_{iteration:06d}.ply"))
                if iteration == opt.stage2_until:
                    light_field_norm = light_field_normalization(mesh)

            # ---------------- adaptive density control of G_scat (Stage I) ----------------
            if opt.scat_densify_from_iter < iteration < opt.scat_densify_until_iter \
                    and scattering.num_points < opt.scat_max_num:
                scattering.add_densification_stats(render_pkg["scat_viewspace_points"],
                                                   render_pkg["scat_visibility_filter"], render_pkg["scat_radii"])
                if iteration % opt.scat_densification_interval == 0:
                    size_threshold = 20 if iteration > opt.scat_opacity_reset_interval else None
                    scattering.densify_and_prune(opt.scat_densify_grad_threshold, opt.scat_prune_opacity_threshold,
                                                 scene.cameras_extent, size_threshold)
                if iteration % opt.scat_opacity_reset_interval == 0:
                    scattering.reset_opacity()

            reflection.zero_fixed_gradients(("xyz", "opacity", "scaling", "rotation")
                                            + (("reflectivity",) if opt.refl_fix_reflectivity else ()))
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
            if iteration == opt.refl_clone_iter:
                model.refl_init_geometry = scattering.capture_geometry()


def prepare_output_and_logger(args):
    print("Output folder: {}".format(args.model_path))
    os.makedirs(os.path.join(args.model_path, "mesh"), exist_ok=True)
    os.makedirs(os.path.join(args.model_path, "visualize"), exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    if TENSORBOARD_FOUND:
        return SummaryWriter(args.model_path)
    print("Tensorboard not available: not logging progress")
    return None


@torch.no_grad()
def evaluate(tb_writer, iteration, scene, model, pipe, background, mode):
    """PSNR / L1 on the test cameras and on a subset of the training cameras."""
    torch.cuda.empty_cache()
    train_cameras = scene.get_train_cameras()
    configs = ({'name': 'test', 'cameras': scene.get_test_cameras()},
               {'name': 'train', 'cameras': [train_cameras[idx % len(train_cameras)] for idx in range(5, 30, 5)]})
    for config in configs:
        if not config['cameras']:
            continue
        l1_test, psnr_test = 0.0, 0.0
        for camera in config['cameras']:
            image = torch.clamp(render(camera, model, pipe, background, mode)["render"], 0.0, 1.0)
            gt_image = torch.clamp(camera.original_image.to("cuda"), 0.0, 1.0)
            l1_test += l1_loss(image, gt_image).double()
            psnr_test += psnr(image, gt_image).mean().double()
        psnr_test /= len(config['cameras'])
        l1_test /= len(config['cameras'])
        print(f"\n[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test:.6f} PSNR {psnr_test:.4f}")
        if tb_writer:
            tb_writer.add_scalar(f"{config['name']}/l1", l1_test, iteration)
            tb_writer.add_scalar(f"{config['name']}/psnr", psnr_test, iteration)
    torch.cuda.empty_cache()


@torch.no_grad()
def save_visualization(model_path, iteration, camera, model, pipe, background, mode):
    """Grid of GT, render, I_scat, R I_refl, normals of G_refl / G_scat, R, F and the error map for a fixed view."""
    pkg = render(camera, model, pipe, background, mode)
    gt = camera.original_image.cuda()
    gray = lambda x: x.repeat(3, 1, 1)
    tiles = [gt, pkg["render"], pkg["scattering_image"], pkg["scat_normal"] * 0.5 + 0.5]
    if mode != ShadingMode.SCATTERING_ONLY:
        tiles += [pkg["reflectivity"] * pkg["reflection_image"], pkg["refl_normal"] * 0.5 + 0.5,
                  gray(pkg["reflectivity"]), pkg["fresnel"]]
    tiles.append(torch.abs(gt - pkg["render"]))
    grid = make_grid([t.clamp(0, 1) for t in tiles], nrow=4)
    scale = grid.shape[-2] / 800
    grid = F.interpolate(grid[None], (int(grid.shape[-2] / scale), int(grid.shape[-1] / scale)))[0]
    save_image(grid, os.path.join(model_path, "visualize", f"{iteration:06d}.png"))
    if mode in (ShadingMode.FORWARD_ENVMAP, ShadingMode.DEFERRED_ENVMAP):
        envmap = model.envmap_forward if mode == ShadingMode.FORWARD_ENVMAP else model.envmap_deferred
        save_image(envmap.to_latlong(), os.path.join(model_path, "visualize", f"{iteration:06d}_envmap.png"))


if __name__ == "__main__":
    parser = ArgumentParser(description="TransmissiveGS training")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=None,
                        help="default: the end of every stage and every 5000 iterations")
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--vis_interval", type=int, default=1000, help="0 disables the visualisation images")
    parser.add_argument("--log_interval", type=int, default=100, help="TensorBoard logging interval of the losses")
    parser.add_argument("--quiet", action="store_true")
    args = parse_with_config(parser)
    if args.test_iterations is None:
        args.test_iterations = sorted({args.stage1_until, args.forward_shading_until, args.stage2_until,
                                       *range(5000, args.iterations + 1, 5000), args.iterations})
    args.save_iterations = sorted(set(args.save_iterations) | {args.iterations})
    if not args.model_path:
        scene_name = os.path.basename(os.path.normpath(args.source_path))
        args.model_path = os.path.join("./output", f"{scene_name}-{datetime.now().strftime('%m%d_%H%M')}")

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args)
    print("\nTraining complete.")
