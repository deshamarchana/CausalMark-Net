"""Portable model definition extracted verbatim from verified training source."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

CFG = {'afsp_gate_cap': 1.0}

def build_dct_filters():

    frequencies = [
        (0, 1),
        (1, 0),
        (1, 1),
        (0, 2),
        (2, 0),
        (2, 1),
        (1, 2),
        (2, 3),
        (3, 2),
        (4, 4),
        (5, 2),
        (6, 6)
    ]

    coordinates = np.arange(8)

    filters = []

    for u, v in frequencies:

        alpha_u = (
            math.sqrt(1 / 8)
            if u == 0
            else math.sqrt(2 / 8)
        )

        alpha_v = (
            math.sqrt(1 / 8)
            if v == 0
            else math.sqrt(2 / 8)
        )

        a = alpha_u * np.cos(
            np.pi * (2 * coordinates + 1)
            * u / 16
        )

        b = alpha_v * np.cos(
            np.pi * (2 * coordinates + 1)
            * v / 16
        )

        filters.append(
            np.outer(a, b)
        )

    bank = torch.tensor(
        np.stack(filters),
        dtype=torch.float32
    ).unsqueeze(1)

    return bank.repeat(
        3, 1, 1, 1
    )

def build_residual_filters():

    filters = torch.tensor([
        [
            [0, -1, 0],
            [-1, 4, -1],
            [0, -1, 0]
        ],
        [
            [1, -2, 1],
            [-2, 4, -2],
            [1, -2, 1]
        ],
        [
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ]
    ], dtype=torch.float32)

    denominator = filters.abs().sum(
        dim=(1, 2),
        keepdim=True
    )

    filters = filters / denominator

    return filters.unsqueeze(1).repeat(
        3, 1, 1, 1
    )

class SpectralEncoder(nn.Module):

    def __init__(self, dimension):

        super().__init__()

        self.register_buffer(
            "dct_filters",
            build_dct_filters()
        )

        self.register_buffer(
            "residual_filters",
            build_residual_filters()
        )

        self.register_buffer(
            "rgb_mean",
            torch.tensor([
                0.485, 0.456, 0.406
            ]).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "rgb_std",
            torch.tensor([
                0.229, 0.224, 0.225
            ]).view(1, 3, 1, 1)
        )

        self.encoder = nn.Sequential(

            nn.Conv2d(
                45, 48,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.GroupNorm(8, 48),
            nn.GELU(),

            nn.Conv2d(
                48, 64,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.GroupNorm(8, 64),
            nn.GELU(),

            nn.Conv2d(
                64, 96,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.GroupNorm(8, 96),
            nn.GELU(),

            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),

            nn.Linear(96, dimension),
            nn.LayerNorm(dimension),
            nn.GELU()
        )

    def forward(self, x):

        rgb = (
            x * self.rgb_std
            + self.rgb_mean
        ).clamp(0.0, 1.0)

        # Twelve AC coefficients for each RGB channel.

        dct = F.conv2d(
            rgb,
            self.dct_filters,
            stride=8,
            groups=3
        )

        dct = torch.asinh(
            dct * 32.0
        )

        # Three high-pass forensic filters per channel.

        padded = F.pad(
            rgb,
            (1, 1, 1, 1),
            mode="reflect"
        )

        residual = F.conv2d(
            padded,
            self.residual_filters,
            groups=3
        )

        residual = F.avg_pool2d(
            residual.abs(),
            kernel_size=8,
            stride=8
        )

        residual = torch.log1p(
            residual * 255.0
        )

        spectral = torch.cat(
            [dct, residual],
            dim=1
        )

        return self.encoder(spectral)

class CausalMarkNet(nn.Module):

    def __init__(
        self,
        dimension=192,
        rank=16,
        pretrained=True
    ):

        super().__init__()

        self.dimension = dimension
        self.rank = rank

        self.spatial = efficientnet_b0(
            weights=(
                EfficientNet_B0_Weights.IMAGENET1K_V1
                if pretrained else None
            )
        )

        self.spatial.classifier = nn.Identity()

        self.spatial_projection = nn.Sequential(
            nn.Linear(1280, dimension),
            nn.LayerNorm(dimension),
            nn.GELU()
        )

        self.spectral = SpectralEncoder(
            dimension
        )

        self.fusion_gate = nn.Sequential(
            nn.Linear(2 * dimension, 64),
            nn.GELU(),
            nn.Linear(64, 2)
        )

        self.fusion_norm = nn.LayerNorm(
            dimension
        )

        # WISE: persistent training-only subspace.

        self.register_buffer(
            "watermark_basis",
            torch.zeros(
                dimension, rank
            )
        )

        self.register_buffer(
            "eigenvalue_strength",
            torch.zeros(rank)
        )

        self.register_buffer(
            "wise_ready",
            torch.tensor(False)
        )

        # AFSP: shared gating function for each
        # watermark-sensitive direction.
        #
        # Sign-invariant coefficient magnitude
        # prevents eigenvector-sign ambiguity.

        self.afsp_gate = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )

        nn.init.zeros_(
            self.afsp_gate[-1].weight
        )

        nn.init.constant_(
            self.afsp_gate[-1].bias,
            -1.5
        )

        self.authenticity_head = nn.Sequential(
            nn.Linear(dimension, 128),
            nn.GELU(),
            nn.Linear(128, 1)
        )

        self.watermark_head = nn.Sequential(
            nn.Linear(dimension, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    def encode(self, x):

        spatial = self.spatial_projection(
            self.spatial(x)
        )

        spectral = self.spectral(x)

        weights = torch.softmax(
            self.fusion_gate(
                torch.cat(
                    [spatial, spectral],
                    dim=1
                )
            ),
            dim=1
        )

        z = self.fusion_norm(
            weights[:, 0:1] * spatial
            + weights[:, 1:2] * spectral
        )

        return z, weights

    def project(self, z):

        if not bool(self.wise_ready.item()):

            gates = z.new_zeros(
                z.shape[0],
                self.rank
            )

            return z, gates

        basis = self.watermark_basis

        coordinates = z @ basis

        norm = z.norm(
            dim=1,
            keepdim=True
        ).clamp_min(1e-6)

        magnitude = (
            coordinates.abs() / norm
        )

        energy_fraction = (
            coordinates.square().sum(
                dim=1,
                keepdim=True
            )
            / norm.square()
        ).expand_as(coordinates)

        eigenvalue = (
            self.eigenvalue_strength
            .unsqueeze(0)
            .expand_as(coordinates)
        )

        gate_input = torch.stack(
            [
                magnitude,
                energy_fraction,
                eigenvalue
            ],
            dim=-1
        )

        gates = torch.sigmoid(
            self.afsp_gate(
                gate_input
            ).squeeze(-1)
        )

        gates = gates * CFG["afsp_gate_cap"]

        projected = z - (
            coordinates * gates
        ) @ basis.T

        return projected, gates

    def forward_all(self, x):

        z, fusion = self.encode(x)

        forensic, gates = self.project(z)

        auth_logits = (
            self.authenticity_head(forensic)
            .squeeze(-1)
        )

        wm_logits = (
            self.watermark_head(z)
            .squeeze(-1)
        )

        return {
            "auth_logits": auth_logits,
            "watermark_logits": wm_logits,
            "raw_features": z,
            "forensic_features": forensic,
            "gates": gates,
            "fusion_weights": fusion
        }

    def forward(self, x):

        # Single-image authenticity inference.

        return self.forward_all(x)[
            "auth_logits"
        ].unsqueeze(-1)
