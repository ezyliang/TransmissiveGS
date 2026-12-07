# Copyright (c) 2020-2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#
# Taken from nvdiffrec (https://github.com/NVlabs/nvdiffrec), renderutils/ops.py.
# Modified for TransmissiveGS (2026): only the GGX pre-filtering of cube maps is kept.

"""GGX pre-filtering of a cube map (split-sum approximation), JIT-compiled CUDA kernels from nvdiffrec."""

import os

import numpy as np
import torch
import torch.utils.cpp_extension

_cached_plugin = None


def _get_plugin():
    """Compile (on first use) and load the CUDA extension."""
    global _cached_plugin
    if _cached_plugin is not None:
        return _cached_plugin

    if os.name == 'nt':
        # make sure cl.exe can be found
        if os.system("where cl.exe >nul 2>nul") != 0:
            import glob
            for edition in ['Enterprise', 'Professional', 'BuildTools', 'Community']:
                paths = sorted(glob.glob(r"C:\Program Files (x86)\Microsoft Visual Studio\*\%s\VC\Tools\MSVC\*\bin\Hostx64\x64"
                                         % edition), reverse=True)
                if paths:
                    os.environ['PATH'] += ';' + paths[0]
                    break
            else:
                raise RuntimeError("Could not locate a supported Microsoft Visual C++ installation")
        ldflags = ['cuda.lib', 'advapi32.lib']
    else:
        ldflags = ['-lcuda']

    source_files = ['c_src/cubemap.cu', 'c_src/common.cpp', 'c_src/bindings.cpp']
    source_paths = [os.path.join(os.path.dirname(__file__), fn) for fn in source_files]
    torch.utils.cpp_extension.load(name='cubemap_filter_plugin', sources=source_paths, extra_cflags=['-DNVDR_TORCH'],
                                   extra_cuda_cflags=['-DNVDR_TORCH'], extra_ldflags=ldflags, with_cuda=True,
                                   verbose=False)
    import cubemap_filter_plugin
    _cached_plugin = cubemap_filter_plugin
    return _cached_plugin


class _SpecularCubemap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cubemap, roughness, costheta_cutoff, bounds):
        out = _get_plugin().specular_cubemap_fwd(cubemap, bounds, roughness, costheta_cutoff)
        ctx.save_for_backward(cubemap, bounds)
        ctx.roughness, ctx.theta_cutoff = roughness, costheta_cutoff
        return out

    @staticmethod
    def backward(ctx, dout):
        cubemap, bounds = ctx.saved_tensors
        cubemap_grad = _get_plugin().specular_cubemap_bwd(cubemap, bounds, dout, ctx.roughness, ctx.theta_cutoff)
        return cubemap_grad, None, None, None


def _ndf_bounds(res, roughness, cutoff):
    """Cut-off angle of the GGX lobe that keeps `cutoff` of its energy, and the per-texel search bounds."""
    def ndf_ggx(alpha_sqr, costheta):
        costheta = np.clip(costheta, 0.0, 1.0)
        d = (costheta * alpha_sqr - costheta) * costheta + 1.0
        return alpha_sqr / (d * d * np.pi)

    costheta = np.cos(np.linspace(0, np.pi / 2.0, 1000000))
    D = np.cumsum(ndf_ggx(roughness ** 4, costheta))
    idx = np.argmax(D >= D[..., -1] * cutoff)
    return costheta[idx], _get_plugin().specular_bounds(res, costheta[idx])


_ndf_bounds_cache = {}


def specular_cubemap(cubemap, roughness, cutoff=0.99):
    """Pre-filter a cube map (6, R, R, 3) with the GGX lobe of the given roughness (differentiable)."""
    assert cubemap.shape[0] == 6 and cubemap.shape[1] == cubemap.shape[2], \
        "Bad shape for cubemap tensor: %s" % str(cubemap.shape)
    key = (cubemap.shape[1], roughness, cutoff)
    if key not in _ndf_bounds_cache:
        _ndf_bounds_cache[key] = _ndf_bounds(*key)
    out = _SpecularCubemap.apply(cubemap, roughness, *_ndf_bounds_cache[key])
    return out[..., 0:3] / out[..., 3:]
