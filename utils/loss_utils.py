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
# The SSIM implementation is taken from 3D Gaussian Splatting, Copyright (C) 2023, Inria, GRAPHDECO research group
# (https://team.inria.fr/graphdeco), distributed under the same license terms.
#

"""Training objective (paper Sec. 4.4, Eq. 13-16)."""

from math import exp

import torch
import torch.nn.functional as F

from utils.image_utils import psnr


def l1_loss(network_output, gt):
    return torch.abs(network_output - gt).mean()


def _gaussian_window(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def _create_window(window_size, channel):
    _1D_window = _gaussian_window(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    return _2D_window.expand(channel, 1, window_size, window_size).contiguous()


def ssim(img1, img2, window_size=11):
    """Mean structural similarity with an 11x11 Gaussian window (sigma 1.5)."""
    channel = img1.size(-3)
    window = _create_window(window_size, channel).to(img1.device).type_as(img1)
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def color_loss(image, gt_image, lambda_dssim):
    """L_c = (1 - lambda) |I - I_GT|_1 + lambda L_D-SSIM(I, I_GT)   (Eq. 13)."""
    Ll1 = l1_loss(image, gt_image)
    return (1.0 - lambda_dssim) * Ll1 + lambda_dssim * (1.0 - ssim(image, gt_image)), Ll1


def normal_consistency_loss(normal, depth_normal, weight=None):
    """L_n = mean over pixels of (1 - n . n_hat)   (Eq. 14, 2DGS), optionally weighted per pixel."""
    error = 1 - (normal * depth_normal).sum(dim=0)
    if weight is not None:
        error = error * weight
    return error[None].mean()


def _closing(weight):
    """Morphological closing of a weight map (H, W) with a window of 1/20 of the image width."""
    window = 2 * (weight.shape[-1] // 40) + 1
    dilate = lambda x: F.max_pool2d(x, window, stride=1, padding=window // 2)
    return -dilate(-dilate(weight[None, None]))[0, 0]


def basin_weight(basin):
    """Weight in [0, 1] of the basins of G_scat (Stage II): 0 below a basin score of 0.25, 1 above 0.5.

    `basin` (H, W) is the per-Gaussian basin score of G_scat (see renderer.scattering_basin) rendered from the
    current view. A pixel of a pane usually blends Gaussians on the pane (dirt, reflections; score 0) with those
    behind it (score 1), hence the low thresholds."""
    return _closing((4 * basin.detach() - 1).clamp(0, 1))


def residual_weight(residual, threshold, basin=None):
    """Residual-guided weight in [0, 1] of the normal consistency loss of G_refl (Stage II).

    `residual` (H, W) is the per-Gaussian Stage I residual of G_scat (see renderer.scattering_residual) rendered
    from the current view. The weight is 0 below `threshold` and 1 above 2 x `threshold`. If the basin score of
    G_scat is given as well, the weight is also 1 in the basins (see basin_weight): there G_scat shows what lies
    behind the surface. A morphological closing (window: 1/20 of the image width) then fills the parts of a
    transmissive surface that are enclosed by the guided region but leave neither evidence themselves, such as the
    frame between two panes."""
    weight = (residual.detach() / threshold - 1).clamp(0, 1)
    if basin is not None:
        weight = torch.maximum(weight, (4 * basin.detach() - 1).clamp(0, 1))
    return _closing(weight)


def normal_smoothness_loss(normal, weight, across=True):
    """L_s: total variation of the normal map of G_refl inside a region of weight `weight` (H, W) (Stage II).

    A transmissive surface that leaves no photometric evidence of its own (the scattering Gaussians already explain
    what is seen through it) is only constrained by this term: it continues the surface smoothly from the parts that
    enclose it, e.g. a car window from the body. With `across` the term also acts between the region and its
    neighbours; without it only between two pixels of the region, which keeps the edge at a frame between two panes."""
    pair = torch.maximum if across else torch.minimum   # `across`: also between the region and its neighbours
    wx = pair(weight[:, 1:], weight[:, :-1])
    wy = pair(weight[1:], weight[:-1])
    return (((normal[:, :, 1:] - normal[:, :, :-1]).abs().sum(dim=0) * wx).mean()
            + ((normal[:, 1:] - normal[:, :-1]).abs().sum(dim=0) * wy).mean())


def depth_anchor_loss(refl_depth, scat_depth, scat_alpha, weight):
    """L_a: outside the residual-guided region G_refl must not lie in front of G_scat (Stage II).

    Where the Stage I residual is small the scattering Gaussians are the surface, and nothing in the image
    constrains reflection Gaussians that float in front of it (R -> 0 there). The relative depth gap by which the
    depth of G_refl falls short of that of G_scat is penalised with weight 1 - `weight`. Over all training views this
    keeps G_refl inside the visual hull of the residual-guided region, the role an object mask would play."""
    scat_depth = scat_depth.detach()
    gap = torch.relu(scat_depth - refl_depth) / scat_depth.clamp_min(1e-3)
    return ((1 - weight) * scat_alpha.detach() * gap).mean()


def rim_anchor_loss(refl_depth, scat_depth, scat_alpha, guide, rim):
    """L_r: G_refl spans the panes between their frames (Stage II, basin guidance).

    Inside the guided region the pane lies on or in front of everything G_scat reconstructs there (the frame, dirt
    on the pane, what is seen through it): G_refl must not lie behind G_scat (weight `guide`). Outside the basins
    G_scat is the surface itself, e.g. the frame of a pane: there G_refl must not lie in front of it either (weight
    `rim`). The panes are then spanned between their frames instead of floating in front of or behind them, which
    keeps the edges between differently oriented panes."""
    scat_depth = scat_depth.detach()
    gap = (refl_depth - scat_depth) / scat_depth.clamp_min(1e-3)
    return (scat_alpha.detach() * (guide * torch.relu(gap) + rim * torch.relu(-gap))).mean()


def disparity_curvature_loss(refl_depth, refl_alpha, weight, scales, limit):
    """L_p: piecewise planarity of the surface of G_refl inside a region of weight `weight` (H, W) (Stage II).

    A plane is linear in disparity (inverse depth) over the image, so the second differences of the disparity of
    G_refl along the rows and columns vanish on it. Their absolute values, relative to the disparity, are penalised
    on `scales` octaves of an image pyramid (pooled with the weight, so that a coarse pixel only averages the region
    itself); a stencil counts with the smallest weight of its three pixels. The L1 norm leaves the creases between
    two planes sharp but removes what bends back and forth: the pits that G_refl inherits where G_scat reconstructs
    the virtual image of a reflection below a glossy surface (a car hood) or the scene behind a pane, and the steps
    by which a pane would otherwise detach from its frame. The coarse octaves carry it across regions that are much
    wider than a Gaussian. Second differences above `limit` (> 0) are truncated: they are occluding edges, which
    must not be bridged."""
    disparity = (refl_alpha / refl_depth.clamp_min(1e-6))[None, None]
    weight = weight[None, None]
    loss = 0.0
    for octave in range(scales):
        if octave > 0:
            mass = F.avg_pool2d(weight, 2)
            disparity = F.avg_pool2d(disparity * weight, 2) / mass.clamp_min(1e-6)
            weight = mass
        d, w = disparity[0, 0], weight[0, 0]
        if min(d.shape) < 3:
            break
        scale = d.detach().clamp_min(1e-6)
        cx = (d[:, 2:] - 2 * d[:, 1:-1] + d[:, :-2]).abs() / scale[:, 1:-1]
        cy = (d[2:] - 2 * d[1:-1] + d[:-2]).abs() / scale[1:-1]
        if limit > 0:
            cx, cy = cx.clamp(max=limit), cy.clamp(max=limit)
        wx = torch.minimum(torch.minimum(w[:, 2:], w[:, 1:-1]), w[:, :-2])
        wy = torch.minimum(torch.minimum(w[2:], w[1:-1]), w[:-2])
        loss = loss + (cx * wx).mean() + (cy * wy).mean()
    return loss


def high_frequency_loss(image, gt_image, threshold):
    """L_hf: mean absolute error over the entries whose error exceeds `threshold`   (Eq. 15)."""
    error = torch.abs(image - gt_image)
    hard = error[error > threshold]
    if hard.numel() == 0:
        return error.sum() * 0.0
    return hard.mean()


class AdaptiveThreshold:
    """Adaptive threshold tau of the high-frequency loss.

    The colour loss L_c of every iteration is recorded; every `interval` iterations tau is set to `multiplier` times
    the mean L_c of the last interval, so that L_hf keeps focusing on the pixels whose error is well above the current
    average error as training converges."""

    def __init__(self, init_value, multiplier, interval):
        self.value = init_value
        self.multiplier = multiplier
        self.interval = interval
        self._history = []

    def update(self, iteration, loss_c):
        self._history.append(loss_c)
        if iteration % self.interval == 0 and self._history:
            self.value = self.multiplier * sum(self._history) / len(self._history)
            self._history.clear()
            return True
        return False


def training_loss(render_pkg, gt_image, opt, iteration, hf_threshold):
    """L = L_c + lambda_n^refl L_n^refl + lambda_n^scat L_n^scat + lambda_hf L_hf   (Eq. 16).

    The normal consistency losses are switched on after `refl_normal_from_iter` / `scat_normal_from_iter`, the
    high-frequency loss in Stage III. Optional residual-guided regularisers of G_refl act in Stage II only:
    lambda_anchor_refl L_a (depth_anchor_loss), lambda_rim_refl L_r and lambda_floor_refl (rim_anchor_loss),
    lambda_curv_refl L_p (disparity_curvature_loss) and, together with L_n^refl, lambda_smooth_refl L_s
    (normal_smoothness_loss). Returns the loss and a dict of scalars for logging."""
    image = render_pkg["render"]
    loss_c, Ll1 = color_loss(image, gt_image, opt.lambda_dssim)
    loss = loss_c
    logs = {"loss_c": loss_c.item(), "l1": Ll1.item(), "psnr": psnr(image, gt_image).mean().item()}

    loss_n_refl = loss_n_scat = loss_hf = torch.zeros((), device="cuda")
    guide = smooth_region = None    # residual-guided weight and region of L_s (Stage II)
    rim = opt.lambda_rim_refl > 0
    if opt.refl_normal_residual_threshold > 0 and opt.stage1_until < iteration <= opt.stage2_until:
        basin = render_pkg.get("scat_basin")
        guide = residual_weight(render_pkg["scat_residual"], opt.refl_normal_residual_threshold, basin)
        smooth_region = guide if basin is None or opt.refl_smooth_guide else basin_weight(basin)
        depths = render_pkg["refl_depth"][0], render_pkg["scat_depth"][0], render_pkg["scat_alpha"][0]
        if rim:
            smooth_region = (4 * basin.detach() - 1).clamp(0, 1)    # every basin on its own: no closing across the frames
            gap = int(opt.refl_rim_gap * guide.shape[-1])
            near = F.max_pool2d(smooth_region[None, None], 2 * gap + 1, 1, gap)[0, 0] if gap > 0 else smooth_region
            loss = loss + opt.lambda_rim_refl * rim_anchor_loss(*depths, guide, guide * (1 - near))
        if opt.lambda_anchor_refl > 0:
            loss = loss + opt.lambda_anchor_refl * depth_anchor_loss(*depths, guide)
        if opt.lambda_floor_refl > 0:    # inside the guided region G_refl must not lie behind G_scat
            loss = loss + opt.lambda_floor_refl * rim_anchor_loss(*depths, guide, 0.0)
        if opt.lambda_curv_refl > 0:
            loss = loss + opt.lambda_curv_refl * disparity_curvature_loss(
                depths[0], render_pkg["refl_alpha"][0], guide, opt.refl_curv_scales, opt.refl_curv_max)
    if opt.lambda_normal_refl > 0 and iteration > opt.refl_normal_from_iter:
        weight = None
        if guide is not None:
            weight = opt.refl_normal_weight_outside + (1 - opt.refl_normal_weight_outside) * guide
            if opt.lambda_smooth_refl > 0:
                loss = loss + opt.lambda_smooth_refl * normal_smoothness_loss(render_pkg["refl_normal"], smooth_region,
                                                                              across=not rim)
        loss_n_refl = normal_consistency_loss(render_pkg["refl_normal"], render_pkg["refl_depth_normal"], weight)
        loss = loss + opt.lambda_normal_refl * loss_n_refl
    if opt.lambda_normal_scat > 0 and iteration > opt.scat_normal_from_iter:
        loss_n_scat = normal_consistency_loss(render_pkg["scat_normal"], render_pkg["scat_depth_normal"])
        loss = loss + opt.lambda_normal_scat * loss_n_scat
    if opt.lambda_hf > 0 and iteration > opt.stage2_until:
        loss_hf = high_frequency_loss(image, gt_image, hf_threshold)
        loss = loss + opt.lambda_hf * loss_hf

    logs.update({"loss_n_refl": loss_n_refl.item(), "loss_n_scat": loss_n_scat.item(), "loss_hf": loss_hf.item(),
                 "loss": loss.item()})
    return loss, logs
