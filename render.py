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

"""Render the test views of a trained model and report PSNR / SSIM / LPIPS (VGG) and the normal MAE.

    python render.py -m output/bookshelf

The normal MAE (degrees) needs ground-truth normal maps: RGBA PNGs named after the test images, holding world-space
normals mapped to [0, 1] with the object marked by alpha. They are read from <source_path>/test_normal by default.
"""

import json
import os
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from lpipsPyTorch.modules.lpips import LPIPS
from renderer import ShadingMode, render
from scene import Scene
from scene.dual_gaussian_model import DualGaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import ssim

# rendered maps saved per view (name -> function of the render package and the background colour)
OUTPUT_MAPS = {
    "render": lambda pkg, bg: pkg["render"],
    "scattering": lambda pkg, bg: pkg["scattering_image"],
    "reflection": lambda pkg, bg: pkg["reflectivity"] * pkg["reflection_image"],
    "reflectivity": lambda pkg, bg: pkg["reflectivity"],
    "fresnel": lambda pkg, bg: pkg["fresnel"],
    # alpha-blended normals of G_refl, mapped to [0, 1] and composited over the background
    "normal": lambda pkg, bg: (pkg["refl_normal"] * 0.5 + 0.5) * pkg["refl_alpha"] + bg[:, None, None] * (1 - pkg["refl_alpha"]),
    "normal_scattering": lambda pkg, bg: pkg["scat_normal"] * 0.5 + 0.5,
}


def _decode_normals(rgb):
    """[0, 255] RGB normal map -> unit vectors."""
    n = rgb[..., :3].astype(np.float64) / 255.0 * 2.0 - 1.0
    return n / np.clip(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8, None)


def normal_mae(normal_map, gt_path):
    """Mean angular error (degrees) between the rendered normal map and the ground truth inside the GT alpha mask.

    `normal_map` is the (3, H, W) "normal" output in [0, 1]; it is quantised to 8 bits exactly as the saved PNG.
    A GT map at a multiple of the render resolution is subsampled. Returns None if the mask is empty
    (e.g. a glass panel seen from behind), so that the view is left out of the mean.
    """
    gt = np.asarray(Image.open(gt_path))
    stride = gt.shape[0] // normal_map.shape[1]
    gt = gt[::stride, ::stride]
    mask = gt[..., 3] > 127
    if not mask.any():
        return None
    pred = normal_map.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    cos = np.clip((_decode_normals(pred)[mask] * _decode_normals(gt)[mask]).sum(-1), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)).mean())


@torch.no_grad()
def render_test_views(dataset, pipe, iteration, save_images, gt_normal_dir=None):
    model = DualGaussianModel(dataset.sh_degree)
    scene = Scene(dataset, model, load_iteration=iteration, shuffle=False)
    assert model.light_field is not None, "the checkpoint does not contain the reflection light field (Stage III)"
    background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    lpips_vgg = LPIPS('vgg', '0.1').cuda()

    out_dir = os.path.join(dataset.model_path, "test", f"iteration_{scene.loaded_iter}")
    if save_images:
        for name in ["gt", *OUTPUT_MAPS]:
            os.makedirs(os.path.join(out_dir, name), exist_ok=True)

    gt_normal_dir = gt_normal_dir or os.path.join(dataset.source_path, "test_normal")
    if not os.path.isdir(gt_normal_dir):
        print(f"No ground-truth normals in {gt_normal_dir}: skipping the normal MAE")
        gt_normal_dir = None

    per_view = {}
    for idx, camera in enumerate(tqdm(scene.get_test_cameras(), desc="Rendering test views")):
        pkg = render(camera, model, pipe, background, ShadingMode.LIGHT_FIELD)
        image = torch.clamp(pkg["render"], 0.0, 1.0)[None]
        gt = torch.clamp(camera.original_image.cuda(), 0.0, 1.0)[None]
        per_view[camera.image_name] = {"PSNR": psnr(image, gt).item(), "SSIM": ssim(image, gt).item(),
                                       "LPIPS": lpips_vgg(image, gt).item()}
        if gt_normal_dir:
            mae = normal_mae(torch.clamp(OUTPUT_MAPS["normal"](pkg, background), 0.0, 1.0),
                             os.path.join(gt_normal_dir, camera.image_name + ".png"))
            if mae is not None:
                per_view[camera.image_name]["MAE"] = mae
        if save_images:
            save_image(gt, os.path.join(out_dir, "gt", f"{idx:05d}.png"))
            for name, fn in OUTPUT_MAPS.items():
                save_image(torch.clamp(fn(pkg, background), 0.0, 1.0), os.path.join(out_dir, name, f"{idx:05d}.png"))

    results = {k: float(np.mean([v[k] for v in per_view.values()])) for k in ("PSNR", "SSIM", "LPIPS")}
    maes = [v["MAE"] for v in per_view.values() if "MAE" in v]
    if maes:
        results["MAE"] = float(np.mean(maes))
    print("  ".join(f"{k} {v:.4f}" for k, v in results.items()))
    with open(os.path.join(dataset.model_path, f"results_test_{scene.loaded_iter}.json"), "w") as f:
        json.dump({"mean": results, "per_view": per_view}, f, indent=2)


if __name__ == "__main__":
    parser = ArgumentParser(description="TransmissiveGS test-view rendering and evaluation")
    model_params = ModelParams(parser, fill_none=True)
    pipeline_params = PipelineParams(parser, fill_none=True)
    parser.add_argument("--iteration", default=-1, type=int, help="checkpoint to load (-1: latest)")
    parser.add_argument("--skip_images", action="store_true", help="only compute the metrics")
    parser.add_argument("--gt_normal_dir", default=None, help="ground-truth normal maps (default: <source_path>/test_normal)")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)
    safe_state(args.quiet)
    render_test_views(model_params.extract(args), pipeline_params.extract(args), args.iteration, not args.skip_images,
                       args.gt_normal_dir)
