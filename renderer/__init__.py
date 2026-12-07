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

"""Deferred shading function of TransmissiveGS (paper Sec. 4.1, Eq. 5): I = (1 - R) I_scat + R I_refl."""

import itertools

import torch
import torch.nn.functional as F

from renderer.rasterizer import rasterize
from renderer.reflection_shading import (shade_gaussians_with_envmap, shade_pixels_with_envmap,
                                         shade_pixels_with_light_field)


class ShadingMode:
    """Source of the reflected radiance, which depends on the training stage."""
    SCATTERING_ONLY = "scattering_only"   # Stage I: G_refl does not exist yet
    FORWARD_ENVMAP = "forward_envmap"     # Stage II (first part): per-Gaussian environment-map shading (Eq. 10)
    DEFERRED_ENVMAP = "deferred_envmap"   # Stage II (second part): per-pixel environment-map shading
    LIGHT_FIELD = "light_field"           # Stage III and the final model: reflection light field Phi_refl


def shading_mode_at(iteration, opt):
    """Shading mode used at a training iteration."""
    if iteration <= opt.stage1_until:
        return ShadingMode.SCATTERING_ONLY
    if iteration <= opt.forward_shading_until:
        return ShadingMode.FORWARD_ENVMAP
    if iteration <= opt.stage2_until:
        return ShadingMode.DEFERRED_ENVMAP
    return ShadingMode.LIGHT_FIELD


def render_reflection(camera, model, pipe, mode):
    """Rasterise G_refl and compute the reflection image I_refl (already multiplied by the Fresnel term F)."""
    refl = model.reflection
    if mode == ShadingMode.FORWARD_ENVMAP:
        colors, fresnel, visibility = shade_gaussians_with_envmap(model.envmap_forward, refl, camera)
        out = rasterize(camera, refl, pipe, colors_precomp=colors,
                        features=torch.cat((refl.get_reflectivity, refl.get_roughness, refl.get_f0, fresnel,
                                            visibility), dim=-1))
        out["reflection"] = out["image"]
        out["fresnel"] = out["features"][5:8]
    else:
        out = rasterize(camera, refl, pipe, colors_precomp=torch.zeros_like(refl.get_xyz),
                        features=torch.cat((refl.get_reflectivity, refl.get_roughness, refl.get_f0), dim=-1))
        f0 = out["features"][2:5]
        normal = out["normal"] / out["alpha"].clamp_min(1e-6)
        if mode == ShadingMode.DEFERRED_ENVMAP:
            out["reflection"], out["fresnel"] = shade_pixels_with_envmap(
                model.envmap_deferred, camera, f0, normal, out["alpha"], out["features"][1:2])
        else:
            out["reflection"], out["fresnel"] = shade_pixels_with_light_field(
                model.light_field, camera, f0, normal, out["depth"], out["alpha"])
    out["reflectivity"] = out["features"][0:1]
    out["roughness"] = out["features"][1:2]
    out["f0"] = out["features"][2:5]
    return out


def render(camera, model, pipe, bg_color, mode=ShadingMode.LIGHT_FIELD):
    """Render the dual-Gaussian model from `camera`.

    The scattering image is I_scat = C_scat * A_scat, where C_scat is the colour of G_scat composited over the
    background and A_scat its accumulated opacity. With the reflectivity map R and the reflection image I_refl the
    final image is (1 - R) I_scat + R I_refl + bg (1 - A_refl), the background being weighted by the coverage A_refl
    of G_refl (which is initialised as a copy of G_scat). This background term keeps G_refl inside the silhouette of
    the scene: if the background is seen through G_scat instead, nothing constrains G_refl outside the object and it
    grows over the whole image. In Stage I the final image is I_scat + bg (1 - A_scat).

    Keys of the returned dict: render, scattering_image, reflection_image, reflectivity, fresnel, f0, roughness,
    and refl_* / scat_* geometry outputs (alpha, normal, depth_normal, depth) and densification statistics
    (viewspace_points, visibility_filter, radii). While `model.scattering_residual` is set (Stage II), the
    per-Gaussian Stage I residual of G_scat is rendered as well (scat_residual), and its basin score if the model
    holds one (scat_basin)."""
    scattering = model.scattering
    scat = rasterize(camera, scattering, pipe, shs=scattering.get_features, features=model.scattering_residual)
    scat_alpha = scat["alpha"]
    scattering_image = (scat["image"] + bg_color[:, None, None] * (1 - scat_alpha)) * scat_alpha

    out = {f"scat_{k}": scat[k] for k in ("alpha", "normal", "depth_normal", "depth", "viewspace_points",
                                           "visibility_filter", "radii")}
    out["scattering_image"] = scattering_image
    if model.scattering_residual is not None:
        guides = scat["features"] / scat_alpha.clamp_min(1e-6)
        out["scat_residual"] = guides[0]
        if guides.shape[0] > 1:
            out["scat_basin"] = guides[1]

    if mode == ShadingMode.SCATTERING_ONLY:
        out["render"] = scattering_image + bg_color[:, None, None] * (1 - scat_alpha)
        return out

    refl = render_reflection(camera, model, pipe, mode)
    R = refl["reflectivity"]
    out["render"] = ((1 - R) * scattering_image + R * refl["reflection"]
                     + bg_color[:, None, None] * (1 - torch.clamp(refl["alpha"], 0.0, 1.0)))
    out.update({"reflection_image": refl["reflection"], "reflectivity": R, "fresnel": refl["fresnel"],
                "f0": refl["f0"], "roughness": refl["roughness"]})
    out.update({f"refl_{k}": refl[k] for k in ("alpha", "normal", "depth_normal", "depth", "viewspace_points",
                                                "visibility_filter", "radii")})
    return out


def _blend_sums(camera, gaussians, pipe, image):
    """(sum_p w_i(p) image(p), sum_p w_i(p)) for every Gaussian i, w_i(p) being its blending weight at pixel p."""
    # this is the gradient of sum_p (image(p), 1) . sum_i w_i(p) c_i with respect to the colour c_i of Gaussian i
    probe = torch.zeros((gaussians.num_points, 3), device="cuda", requires_grad=True)
    blended = rasterize(camera, gaussians, pipe, colors_precomp=probe)["image"]
    total = (blended[0] * image).sum() + blended[1].sum()
    return torch.autograd.grad(total, probe)[0][:, :2]


def scattering_residual(cameras, model, pipe, bg_color, radius=0.0, floor=0.0):
    """Per-Gaussian Stage I residual of G_scat (N, 1), the guide of the normal consistency loss of G_refl.

    In every training view the residual r = I_GT - I_scat (Eq. 9) is averaged over a small window (1/20 of the image
    width) before its magnitude is taken: the zero-mean fitting error of fine texture cancels, whereas the residual
    left by a reflective or transmissive surface is coherent and survives. Every Gaussian then receives the mean of
    this low-pass residual over the pixels of all views it contributes to, weighted by its blending weights.
    Attached to the Gaussians, the residual is consistent across views and follows the geometry of the scene when it
    is rendered: a surface seen through glass keeps a large value, a diffuse background next to it a small one.

    If `radius` > 0 every Gaussian whose own residual is at least `floor` finally takes the largest mean residual of
    the 27 cells of size `radius` around it (hysteresis thresholding in 3D). This extends the guide to the parts of a
    transmissive surface that reflect too weakly to leave a clear residual themselves but adjoin parts that do,
    without reaching a background that is only close in the image, or a diffuse surface that merely touches the
    transmissive one."""
    scattering = model.scattering
    sums = torch.zeros((scattering.num_points, 2), device="cuda")
    for camera in cameras:
        with torch.no_grad():
            gt_image = camera.original_image.cuda()
            scattering_image = render(camera, model, pipe, bg_color, ShadingMode.SCATTERING_ONLY)["render"]
            window = 2 * (gt_image.shape[-1] // 40) + 1
            residual = F.avg_pool2d((gt_image - scattering_image)[None], window, stride=1, padding=window // 2,
                                    count_include_pad=False).abs().mean(dim=1)[0]
        sums += _blend_sums(camera, scattering, pipe, residual)
    values = own = sums[:, 0] / sums[:, 1].clamp_min(1e-6)
    if radius > 0:
        cell = torch.floor(scattering.get_xyz.detach() / radius).long()
        cell = cell - cell.min(dim=0).values + 1
        size = cell.max(dim=0).values + 2
        key = lambda c: (c[:, 0] * size[1] + c[:, 1]) * size[2] + c[:, 2]
        keys, inverse = torch.unique(key(cell), return_inverse=True)
        weight = torch.zeros(len(keys), device="cuda").index_add_(0, inverse, sums[:, 1])
        mean = torch.zeros(len(keys), device="cuda").index_add_(0, inverse, sums[:, 0]) / weight.clamp_min(1e-6)
        mean[weight < 1.0] = 0.0   # cells that are hardly ever seen
        for offset in itertools.product((-1, 0, 1), repeat=3):
            query = key(cell + torch.tensor(offset, device="cuda"))
            index = torch.searchsorted(keys, query).clamp_max(len(keys) - 1)
            values = torch.maximum(values, torch.where(keys[index] == query, mean[index], torch.zeros_like(values)))
        values = torch.where(own >= floor, values, own)
    return values[:, None]


def _fill_basins(disparity):
    """Grey-scale hole filling of a disparity map (H, W): every regional minimum that is not connected to the image
    border is raised to the level of the lowest point of its rim."""
    def min4(x):   # minimum over the 4-neighbourhood
        x = x[None, None]
        return torch.minimum(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))[0, 0]

    filled = torch.full_like(disparity, float("inf"))
    filled[0], filled[-1], filled[:, 0], filled[:, -1] = disparity[0], disparity[-1], disparity[:, 0], disparity[:, -1]
    for step in range(8 * max(disparity.shape)):
        update = torch.maximum(disparity, min4(filled))
        if step % 50 == 49 and torch.equal(update, filled):
            break
        filled = update
    return filled


def scattering_basin(cameras, model, pipe, margin, min_width=0.0):
    """Per-Gaussian basin score of G_scat (N, 1) in [0, 1], the second guide of the reflection Gaussians.

    What G_scat reconstructs behind a transmissive surface (the content seen through a pane) or behind a reflective
    one (the virtual image of a strong reflection) lies behind the opaque rim that encloses it: in the disparity map
    of G_scat it is a basin, a regional minimum that is not connected to the image border. A diffuse surface has no
    basin, however large its residual. In every training view the basins are found by grey-scale hole filling (a
    pixel belongs to one if the filled disparity exceeds its own by more than `margin`, relatively; basins narrower
    than `min_width` x the image width, such as the gaps of a lattice or between branches, are ignored), and every
    Gaussian receives the fraction of the pixels it contributes to, over all views, that lie in a basin. This marks
    the transmissive surfaces that reflect too weakly to leave a residual (Eq. 9), which the residual alone cannot
    tell from the diffuse surroundings."""
    scattering = model.scattering
    sums = torch.zeros((scattering.num_points, 2), device="cuda")
    for camera in cameras:
        with torch.no_grad():
            out = rasterize(camera, scattering, pipe, shs=scattering.get_features)
            disparity = (out["alpha"] / out["depth"].clamp_min(1e-6) * (out["depth"] > 0))[0]
            filled = _fill_basins(disparity)
            basin = ((filled - disparity) > margin * filled).float()
            window = 2 * int(min_width * basin.shape[-1] / 2) + 1
            if window > 1:   # morphological opening
                core = -F.max_pool2d(-basin[None, None], window, stride=1, padding=window // 2)
                basin = F.max_pool2d(core, window, stride=1, padding=window // 2)[0, 0] * basin
        sums += _blend_sums(camera, scattering, pipe, basin)
    return (sums[:, 0] / sums[:, 1].clamp_min(1e-6))[:, None]
