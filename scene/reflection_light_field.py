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

"""Reflection light field Phi_refl (paper Sec. 4.3)."""

import torch
import torch.nn as nn


def fourier_encoding(x, num_frequencies):
    """Fourier features gamma(x) = [x, sin(2^0 x), cos(2^0 x), ..., sin(2^(L-1) x), cos(2^(L-1) x)] (paper Eq. 12).

    As in the implementation used for the paper, the raw input is included and the frequencies are 2^k (the
    constant factor pi of Eq. 12 is absorbed by the first network layer)."""
    encoding = [x]
    frequency_bands = 2.0 ** torch.linspace(0.0, num_frequencies - 1, num_frequencies, dtype=x.dtype, device=x.device)
    for freq in frequency_bands:
        encoding.append(torch.sin(x * freq))
        encoding.append(torch.cos(x * freq))
    return torch.cat(encoding, dim=-1)


class ReflectionLightField(nn.Module):
    """Phi_refl(x_refl, w_r): reflected radiance at surface point x_refl along the reflection direction w_r.

    The first four layers process only gamma(x_refl); their output is concatenated with gamma(w_r) and, through a
    skip connection, with gamma(x_refl) again; four more layers and a sigmoid output layer give the colour.
    Hidden width 256 and L = 12 for both encodings.

    x_refl is normalised to [-1, 1] by the bounding box of the reflection-Gaussian geometry; the normalisation
    (`translation`, `scale`) is stored with the network: x_normalised = (x_refl + translation) * scale."""

    def __init__(self, translation, scale, num_frequencies=12, hidden_dim=256):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.register_buffer("translation", torch.as_tensor(translation, dtype=torch.float32).reshape(3))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32).reshape(()))
        encoded_dim = 3 + 3 * 2 * num_frequencies

        self.position_layers = nn.Sequential(
            nn.Linear(encoded_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
        )
        self.radiance_layers = nn.Sequential(
            nn.Linear(hidden_dim + 2 * encoded_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3), nn.Sigmoid(),
        )

    def normalize_position(self, x_refl):
        return (x_refl + self.translation) * self.scale

    def forward(self, x_refl, w_r):
        """x_refl: (N, 3) world-space surface points; w_r: (N, 3) reflection directions. Returns (N, 3) radiance."""
        position_encoded = fourier_encoding(self.normalize_position(x_refl), self.num_frequencies)
        direction_encoded = fourier_encoding(torch.nn.functional.normalize(w_r, p=2, dim=-1), self.num_frequencies)
        position_features = self.position_layers(position_encoded)
        return self.radiance_layers(torch.cat([position_features, direction_encoded, position_encoded], dim=-1))
