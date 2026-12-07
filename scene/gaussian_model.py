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
# (https://team.inria.fr/graphdeco), and 2D Gaussian Splatting (https://github.com/hbb1/2d-gaussian-splatting),
# distributed under the same license terms.
#

"""Base class of a set of 2D Gaussian disks (paper Sec. 3), shared by the scattering and the reflection Gaussians."""

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from torch import nn

from utils.general_utils import build_rotation, safe_normalize


class GaussianModel:
    """A set of 2D Gaussian disks with centre p_k, rotation (t_u, t_v), scales (s_u, s_v) and opacity alpha.

    Every learnable attribute `a` listed in ATTRIBUTES is stored as the nn.Parameter `self._a`. The parameters of both
    Gaussian sets are optimised by the single Adam optimizer of DualGaussianModel, in which the attribute `a` of this
    set lives in the parameter group named `group_prefix + a`. This class implements the adaptive density control of
    3DGS (clone / split / prune) on top of that optimizer."""

    ATTRIBUTES = ("xyz", "opacity", "scaling", "rotation")

    def __init__(self, group_prefix: str):
        self.group_prefix = group_prefix
        self.optimizer = None
        self.fixed = None   # optional (N,) mask of Gaussians that are excluded from optimisation and density control
        self.percent_dense = 0.0
        self.active_sh_degree = 0
        for name in self.ATTRIBUTES:
            setattr(self, "_" + name, torch.empty(0))
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)

    # ------------------------------------------------------------------------------------------ attributes
    @property
    def num_points(self):
        return self._xyz.shape[0]

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    @property
    def get_rotation(self):
        return torch.nn.functional.normalize(self._rotation)

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    def get_normal(self, camera_center):
        """Unit normals of the disks (third axis of the rotation), flipped to face the camera."""
        normals = build_rotation(self._rotation)[:, :, 2]
        view_dir = safe_normalize(self.get_xyz - camera_center)
        facing = (normals * -view_dir).sum(dim=-1, keepdim=True) >= 0
        return safe_normalize(normals * torch.where(facing, 1, -1))

    def _params(self):
        return {name: getattr(self, "_" + name) for name in self.ATTRIBUTES}

    def _set_params(self, tensors):
        for name, tensor in tensors.items():
            setattr(self, "_" + name, tensor)

    def reset_densification_stats(self):
        self.xyz_gradient_accum = torch.zeros((self.num_points, 1), device="cuda")
        self.denom = torch.zeros((self.num_points, 1), device="cuda")
        self.max_radii2D = torch.zeros((self.num_points,), device="cuda")

    # ------------------------------------------------------------------------------------------ optimizer
    def param_groups(self, learning_rates):
        """Adam parameter groups of this set; `learning_rates` maps attribute name -> learning rate."""
        return [{'params': [getattr(self, "_" + name)], 'lr': learning_rates[name], 'name': self.group_prefix + name}
                for name in self.ATTRIBUTES]

    def _own_groups(self):
        for group in self.optimizer.param_groups:
            name = group["name"]
            if name.startswith(self.group_prefix) and name[len(self.group_prefix):] in self.ATTRIBUTES:
                yield name[len(self.group_prefix):], group

    def set_learning_rate(self, names, lr):
        for name, group in self._own_groups():
            if name in names:
                group['lr'] = lr

    def replace_params(self, tensors):
        """Replace whole parameter tensors (and drop their Adam state), e.g. when the set is (re-)initialised."""
        for name, group in self._own_groups():
            if name in tensors:
                self.optimizer.state.pop(group["params"][0], None)
                group["params"] = [nn.Parameter(tensors[name].requires_grad_(True))]
                setattr(self, "_" + name, group["params"][0])
        self.fixed = None
        self.reset_densification_stats()

    def replace_tensor_in_optimizer(self, tensor, name):
        """Replace one parameter tensor and reset its Adam moments to zero."""
        for attr, group in self._own_groups():
            if attr != name:
                continue
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is None:
                continue
            stored_state["exp_avg"] = torch.zeros_like(tensor)
            stored_state["exp_avg_sq"] = torch.zeros_like(tensor)
            del self.optimizer.state[group['params'][0]]
            group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
            self.optimizer.state[group['params'][0]] = stored_state
            setattr(self, "_" + name, group["params"][0])

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for name, group in self._own_groups():
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]
                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
            optimizable_tensors[name] = group["params"][0]
        return optimizable_tensors

    def _cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for name, group in self._own_groups():
            extension_tensor = tensors_dict[name]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)),
                                                       dim=0)
                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
            optimizable_tensors[name] = group["params"][0]
        return optimizable_tensors

    # ------------------------------------------------------------------------------------------ densification
    def add_densification_stats(self, viewspace_points, visibility_filter, radii):
        """Accumulate the screen-space positional gradients and the maximum 2D radii of the visible Gaussians."""
        self.max_radii2D[visibility_filter] = torch.max(self.max_radii2D[visibility_filter], radii[visibility_filter])
        self.xyz_gradient_accum[visibility_filter] += torch.norm(viewspace_points.grad[visibility_filter], dim=-1,
                                                                 keepdim=True)
        self.denom[visibility_filter] += 1

    def zero_fixed_gradients(self, names):
        """Zero the gradients of the given attributes for the fixed Gaussians, which Adam then leaves unchanged."""
        if self.fixed is not None:
            for name in names:
                grad = getattr(self, "_" + name).grad
                if grad is not None:
                    grad[self.fixed] = 0.0

    def prune_points(self, mask):
        if self.fixed is not None:
            mask = mask & ~self.fixed
            self.fixed = self.fixed[~mask]
        valid = ~mask
        self._set_params(self._prune_optimizer(valid))
        self.xyz_gradient_accum = self.xyz_gradient_accum[valid]
        self.denom = self.denom[valid]
        self.max_radii2D = self.max_radii2D[valid]

    def _densification_postfix(self, new_tensors):
        if self.fixed is not None:
            self.fixed = torch.cat((self.fixed, torch.zeros(len(new_tensors["xyz"]), device="cuda", dtype=bool)))
        self._set_params(self._cat_tensors_to_optimizer(new_tensors))
        self.reset_densification_stats()

    def _rows(self, mask):
        return {name: tensor[mask] for name, tensor in self._params().items()}

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        """Split large Gaussians with high gradients into N smaller ones sampled on the disk."""
        padded_grad = torch.zeros((self.num_points,), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected = padded_grad >= grad_threshold
        selected = torch.logical_and(selected, torch.max(self.get_scaling, dim=1).values > self.percent_dense * scene_extent)
        if self.fixed is not None:
            selected = selected & ~self.fixed

        stds = self.get_scaling[selected].repeat(N, 1)
        stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        samples = torch.normal(mean=torch.zeros_like(stds), std=stds)
        rots = build_rotation(self._rotation[selected]).repeat(N, 1, 1)
        new = {name: t.repeat(N, *([1] * (t.dim() - 1))) for name, t in self._rows(selected).items()}
        new["xyz"] = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected].repeat(N, 1)
        new["scaling"] = torch.log(self.get_scaling[selected].repeat(N, 1) / (0.8 * N))
        self._densification_postfix(new)

        prune_filter = torch.cat((selected, torch.zeros(N * selected.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        """Duplicate small Gaussians with high gradients."""
        selected = torch.norm(grads, dim=-1) >= grad_threshold
        selected = torch.logical_and(selected, torch.max(self.get_scaling, dim=1).values <= self.percent_dense * scene_extent)
        if self.fixed is not None:
            selected = selected & ~self.fixed
        self._densification_postfix(self._rows(selected))

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        """Clone / split by the accumulated gradients, then prune transparent and (optionally) oversized Gaussians."""
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------------------------------ PLY I/O
    # PLY column prefixes (3DGS naming); attributes not listed here use their own name
    PLY_NAMES = {"features_dc": "f_dc", "features_rest": "f_rest", "scaling": "scale", "rotation": "rot"}

    def _ply_columns(self, name, width):
        if name == "xyz":
            return ['x', 'y', 'z']
        prefix = self.PLY_NAMES.get(name, name)
        return [prefix] if width == 1 else [f"{prefix}_{i}" for i in range(width)]

    @staticmethod
    def _to_ply_array(tensor):
        """(N, C) numpy array of a parameter; SH coefficients (N, K, 3) are stored channel-major, as in 3DGS."""
        tensor = tensor.detach()
        if tensor.dim() == 3:
            tensor = tensor.transpose(1, 2).flatten(start_dim=1)
        return tensor.contiguous().cpu().numpy()

    def _from_ply_array(self, name, array):
        """Inverse of _to_ply_array (overridden by sets that store SH coefficients)."""
        return torch.tensor(array, dtype=torch.float, device="cuda")

    def save_ply(self, path):
        names, arrays = [], []
        for name, tensor in self._params().items():
            array = self._to_ply_array(tensor)
            names += self._ply_columns(name, array.shape[1])
            arrays.append(array)
        attributes = np.concatenate(arrays, axis=1)
        elements = np.empty(attributes.shape[0], dtype=[(n, 'f4') for n in names])
        elements[:] = list(map(tuple, attributes))
        PlyData([PlyElement.describe(elements, 'vertex')]).write(path)

    def capture_geometry(self):
        """Copy of (position, opacity, scale, rotation), the attributes that G_refl takes over from G_scat."""
        return tuple(t.data.clone() for t in (self._xyz, self._opacity, self._scaling, self._rotation))

    def load_ply(self, path):
        vertex = PlyData.read(path).elements[0]
        properties = [p.name for p in vertex.properties]
        for name in self.ATTRIBUTES:
            prefix = self.PLY_NAMES.get(name, name)
            if name == "xyz":
                columns = ['x', 'y', 'z']
            elif prefix in properties:
                columns = [prefix]
            else:
                columns = sorted((p for p in properties if p.startswith(prefix + "_") and p[len(prefix) + 1:].isdigit()),
                                 key=lambda p: int(p.rsplit("_", 1)[1]))
            array = np.stack([np.asarray(vertex[c]) for c in columns], axis=1)
            setattr(self, "_" + name, nn.Parameter(self._from_ply_array(name, array).requires_grad_(True)))
        self.reset_densification_stats()
