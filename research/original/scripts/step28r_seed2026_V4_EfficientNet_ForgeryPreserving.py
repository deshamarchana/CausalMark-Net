
import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import cv2
import json
import math
import time
import hashlib
import traceback

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from datetime import datetime
from collections import defaultdict
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.metrics import roc_auc_score

import cwib_watermarks_v1 as wm
import step07_baseline_training as baseline

ROOT = Path(r"E:\CausalMark_Net")

REPORTS = ROOT / "reports"
SPLITS = ROOT / "splits"
CONFIGS = ROOT / "configs"
RESULTS = Path('E:\\CausalMark_Net\\results\\step28r_seed2026\\V4_EfficientNet_ForgeryPreserving')
CHECKPOINTS = Path('E:\\CausalMark_Net\\checkpoints\\step28r_seed2026\\V4_EfficientNet_ForgeryPreserving')

OUTPUT = REPORTS / "step28r_seed2026_V4_EfficientNet_ForgeryPreserving_report.json"

for directory in [
    REPORTS, SPLITS, CONFIGS,
    RESULTS, CHECKPOINTS
]:
    directory.mkdir(parents=True, exist_ok=True)

CFG = {'seed': 2026,
 'embedding_dimension': 192,
 'watermark_subspace_rank': 16,
 'calibration_pairs_per_manipulation': 96,
 'lambda_watermark': 0.15,
 'lambda_counterfactual': 0.15,
 'lambda_interaction': 0.1,
 'lambda_separation': 0.025,
 'lambda_robust': 0.1,
 'robust_temperature': 0.25,
 'batch_pairs': 8,
 'max_epochs': 12,
 'patience': 4,
 'learning_rate': 0.0001,
 'minimum_learning_rate': 1e-06,
 'weight_decay': 0.0001,
 'minimum_improvement': 0.0001,
 'afsp_gate_cap': 1.0,
 'v3_forgery_protection': 1.0,
 'v3_clean_protection': 1.0,
 'precision': 'FP32',
 'v4_backbone': 'EfficientNet-B0',
 'v4_variant': 'V4_EfficientNet_ForgeryPreserving',
 'v4_spatial_spectral_fusion': True,
 'v4_counterfactual_projection': True}

START = time.time()

report = {
    "project": "CausalMark-Net",
    "step": "09",
    "timestamp": datetime.now().isoformat(),
    "status": "RUNNING",
    "configuration": CFG,
    "errors": [],
    "warnings": [],
    "history": []
}

cv2.setNumThreads(1)

report["step28r_seed2026_experiment"] = {'name': 'V4_EfficientNet_ForgeryPreserving', 'description': 'Forgery-preserving watermark subspace estimation with clean-feature protection', 'v3_projection': True, 'development_seed': 42, 'test_evaluation_permitted': False}


# ------------------------------------------------------------
# 1. Utilities
# ------------------------------------------------------------

def save_report():

    report["elapsed_minutes"] = round(
        (time.time() - START) / 60,
        3
    )

    baseline.atomic_json(
        report,
        OUTPUT
    )


def heading(message):

    print("\n" + "=" * 75)
    print(message)
    print("=" * 75, flush=True)


# ------------------------------------------------------------
# 2. Fixed spectral analysis filters
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# 3. Spatial-spectral forensic encoder
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# 4. Proposed CausalMark-Net architecture
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# 5. Training-only WISE calibration panel
# ------------------------------------------------------------

def build_calibration_panel(records):

    by_method = defaultdict(list)

    for row in records["train"]:

        by_method[
            row["manipulation"]
        ].append(row)

    calibration = []

    for method, group in sorted(
        by_method.items()
    ):

        ranked = sorted(
            group,
            key=lambda x: wm.stable_seed(
                "WISE_CALIBRATION_V1",
                x["pair_id"],
                CFG["seed"]
            )
        )

        used_groups = set()

        selected = []

        for row in ranked:

            if row["source_group"] in used_groups:

                continue

            used_groups.add(
                row["source_group"]
            )

            selected.append(row)

            if len(selected) >= CFG[
                "calibration_pairs_per_manipulation"
            ]:

                break

        calibration.extend(selected)

    assert len(calibration) > CFG[
        "watermark_subspace_rank"
    ]

    panel = []

    for row in calibration:

        condition = row["conditions"][
            row["offset"]
        ]

        assert condition["method"] in (
            wm.SEEN_METHODS
        )

        panel.append({
            "pair_id": row["pair_id"],
            "source_group": row["source_group"],
            "manipulation_method": row["manipulation"],
            "quad_id": condition["quad_id"],
            "watermark_method": condition["method"],
            "strength": condition["strength"],
            "seed_hex": f"{condition['seed']:016x}"
        })

    path = SPLITS / "step28r_seed2026_V4_EfficientNet_ForgeryPreserving_wise_panel.csv"

    baseline.atomic_csv(
        pd.DataFrame(panel),
        path
    )

    report["wise_calibration"] = {
        "training_pairs": len(calibration),
        "source_groups": len({
            row["source_group"]
            for row in calibration
        }),
        "manifest": str(path),
        "manifest_sha256": baseline.sha256_file(
            path
        ),
        "split": "train",
        "heldout_watermarks_used": False
    }

    return calibration


# ------------------------------------------------------------
# 6. Watermark Intervention Subspace Estimation
# ------------------------------------------------------------


@torch.no_grad()
def fit_wise(model, calibration, device):

    model.eval()

    loader = baseline.make_loader(

        calibration,

        "val",

        True,

        0,

        CFG["seed"]
    )

    d = CFG["embedding_dimension"]

    rank = model.rank

    Cw = torch.zeros(

        d, d,

        dtype=torch.float64
    )

    Cf = torch.zeros_like(Cw)

    Cc = torch.zeros_like(Cw)

    watermark_denominator = 0.0

    forgery_denominator = 0.0

    clean_denominator = 0.0

    processed = 0

    for batch in loader:

        images, weights, _, _, _ = batch

        x, b, slots = baseline.normalize_gpu(

            images,

            device
        )

        assert slots == 4

        features, _ = model.encode(x)

        z = features.reshape(

            b, 4, d

        ).cpu().double()

        w = weights.cpu().double()

        # ----------------------------------------------------
        # Factorial watermark intervention contrasts
        # ----------------------------------------------------

        watermark_real = z[:, 2] - z[:, 0]

        watermark_fake = z[:, 3] - z[:, 1]

        watermark_delta = torch.cat([

            watermark_real,

            watermark_fake

        ], dim=0)

        watermark_weights = torch.cat([

            w[:, 0],

            w[:, 1]

        ], dim=0)

        Cw += watermark_delta.T @ (

            watermark_delta

            * watermark_weights[:, None]
        )

        watermark_denominator += float(

            watermark_weights.sum().item()
        )

        # ----------------------------------------------------
        # Forgery-discriminative feature contrasts
        # ----------------------------------------------------

        forgery_clean = z[:, 1] - z[:, 0]

        forgery_marked = z[:, 3] - z[:, 2]

        forgery_delta = torch.cat([

            forgery_clean,

            forgery_marked

        ], dim=0)

        pair_weights = (

            w[:, 0] + w[:, 1]

        ) / 2

        forgery_weights = torch.cat([

            pair_weights,

            pair_weights

        ], dim=0)

        Cf += forgery_delta.T @ (

            forgery_delta

            * forgery_weights[:, None]
        )

        forgery_denominator += float(

            forgery_weights.sum().item()
        )

        # ----------------------------------------------------
        # Protection of clean-image feature energy
        # ----------------------------------------------------

        clean_features = torch.cat([

            z[:, 0],

            z[:, 1]

        ], dim=0)

        clean_weights = torch.cat([

            w[:, 0],

            w[:, 1]

        ], dim=0)

        Cc += clean_features.T @ (

            clean_features

            * clean_weights[:, None]
        )

        clean_denominator += float(

            clean_weights.sum().item()
        )

        processed += b

    assert processed == len(calibration)

    assert watermark_denominator > 0

    assert forgery_denominator > 0

    assert clean_denominator > 0

    Cw /= watermark_denominator

    Cf /= forgery_denominator

    Cc /= clean_denominator

    Cw = (Cw + Cw.T) / 2

    Cf = (Cf + Cf.T) / 2

    Cc = (Cc + Cc.T) / 2

    for matrix in [Cw, Cf, Cc]:

        assert torch.isfinite(matrix).all()

    eps = 1e-12

    identity = torch.eye(

        d,

        dtype=torch.float64
    )

    # --------------------------------------------------------
    # Normalize the second-moment matrices
    # --------------------------------------------------------

    Cw_normalized = (

        Cw / torch.trace(Cw).clamp_min(eps)
    )

    Cf_normalized = (

        Cf / torch.trace(Cf).clamp_min(eps)
    )

    Cc_normalized = (

        Cc / torch.trace(Cc).clamp_min(eps)
    )

    # --------------------------------------------------------
    # Positive-definite protection matrix
    #
    # S = I + alpha * d * Cf + beta * d * Cc
    #
    # High forgery or clean-image energy increases the
    # cost of selecting that direction for suppression.
    # --------------------------------------------------------

    alpha = CFG["v3_forgery_protection"]

    beta = CFG["v3_clean_protection"]

    protection = (

        identity

        + alpha * d * Cf_normalized

        + beta * d * Cc_normalized
    )

    protection = (

        protection + protection.T

    ) / 2

    p_values, p_vectors = torch.linalg.eigh(

        protection
    )

    assert p_values.min().item() > 0

    inverse_sqrt = (

        p_vectors

        @ torch.diag(

            p_values.rsqrt()
        )

        @ p_vectors.T
    )

    # --------------------------------------------------------
    # Generalized eigenvalue problem:
    #
    # Cw v = lambda S v
    # --------------------------------------------------------

    selective_operator = (

        inverse_sqrt

        @ Cw_normalized

        @ inverse_sqrt
    )

    selective_operator = (

        selective_operator

        + selective_operator.T

    ) / 2

    selective_values, selective_vectors = (

        torch.linalg.eigh(selective_operator)
    )

    order = torch.argsort(

        selective_values,

        descending=True
    )

    selected = (

        inverse_sqrt

        @ selective_vectors[:, order[:rank]]
    )

    # Orthonormalize the selected span so the original
    # adaptive projection remains mathematically valid.

    basis, _ = torch.linalg.qr(

        selected,

        mode="reduced"
    )

    # Diagonalize watermark energy inside the selected span.
    # This produces an orthonormal basis with corresponding
    # direction-specific watermark energy strengths.

    subspace_operator = basis.T @ Cw @ basis

    subspace_operator = (

        subspace_operator

        + subspace_operator.T

    ) / 2

    values, rotation = torch.linalg.eigh(

        subspace_operator
    )

    order = torch.argsort(

        values,

        descending=True
    )

    values = values[order].clamp_min(0)

    basis = basis @ rotation[:, order]

    assert values[0].item() > 0

    gram = basis.T @ basis

    orthogonality_error = float(

        (

            gram

            - torch.eye(

                rank,

                dtype=torch.float64
            )

        ).abs().max().item()
    )

    assert orthogonality_error < 1e-5

    # --------------------------------------------------------
    # Register the training-only selected projection basis
    # --------------------------------------------------------

    model.watermark_basis.copy_(

        basis.to(

            device=device,

            dtype=torch.float32
        )
    )

    model.eigenvalue_strength.copy_(

        (

            values / values[0]

        ).to(

            device=device,

            dtype=torch.float32
        )
    )

    model.wise_ready.fill_(True)

    # --------------------------------------------------------
    # Quantitative selectivity diagnostics
    # --------------------------------------------------------

    def energy_ratio(matrix):

        numerator = torch.trace(

            basis.T @ matrix @ basis
        )

        denominator = torch.trace(

            matrix

        ).clamp_min(eps)

        return float(

            (numerator / denominator).item()
        )

    watermark_ratio = energy_ratio(Cw)

    forgery_ratio = energy_ratio(Cf)

    clean_ratio = energy_ratio(Cc)

    stats = {

        "calibration_pairs": processed,

        "rank": rank,

        "orthogonality_error":

            orthogonality_error,

        "subspace_energy_ratio":

            watermark_ratio,

        "largest_eigenvalue":

            float(values[0].item()),

        "watermark_contrast_energy_ratio":

            watermark_ratio,

        "forgery_contrast_energy_ratio":

            forgery_ratio,

        "clean_feature_energy_ratio":

            clean_ratio,

        "watermark_to_forgery_selectivity":

            watermark_ratio

            / max(forgery_ratio, eps),

        "watermark_to_clean_selectivity":

            watermark_ratio

            / max(clean_ratio, eps),

        "forgery_protection_coefficient":

            alpha,

        "clean_protection_coefficient":

            beta
    }

    report.setdefault(

        "v3_subspace_diagnostics",

        []

    ).append(stats)

    print(

        "V3-WISE | "

        f"Watermark energy={watermark_ratio:.5f} | "

        f"Forgery energy={forgery_ratio:.5f} | "

        f"Clean energy={clean_ratio:.5f}",

        flush=True
    )

    return stats



# ------------------------------------------------------------
# 7. Proposed unified objective function
# ------------------------------------------------------------

def calculate_loss(
    model,
    output,
    weights,
    group_ids
):

    b = weights.shape[0]

    auth = output[
        "auth_logits"
    ].reshape(b, 4)

    watermark = output[
        "watermark_logits"
    ].reshape(b, 4)

    z = output[
        "raw_features"
    ].reshape(b, 4, -1)

    forensic = output[
        "forensic_features"
    ].reshape(b, 4, -1)

    auth_labels = auth.new_tensor(
        [0, 1, 0, 1]
    ).expand_as(auth)

    wm_labels = auth.new_tensor(
        [0, 0, 1, 1]
    ).expand_as(watermark)

    auth_losses = (
        F.binary_cross_entropy_with_logits(
            auth,
            auth_labels,
            reduction="none"
        )
        * weights
    )

    loss_auth = auth_losses.mean()

    loss_watermark = (
        F.binary_cross_entropy_with_logits(
            watermark,
            wm_labels,
            reduction="none"
        )
        * weights
    ).mean()

    # Counterfactual prediction consistency.

    probabilities = torch.sigmoid(auth)

    loss_counterfactual = (
        (
            probabilities[:, 2]
            - probabilities[:, 0]
        ).square()
        * weights[:, 0]

        + (
            probabilities[:, 3]
            - probabilities[:, 1]
        ).square()
        * weights[:, 1]
    ).mean() / 2

    # CFIL: watermark-forgery interaction consistency.

    normalized = F.normalize(
        forensic,
        p=2,
        dim=-1,
        eps=1e-6
    )

    manipulation_clean = (
        normalized[:, 1]
        - normalized[:, 0]
    )

    manipulation_marked = (
        normalized[:, 3]
        - normalized[:, 2]
    )

    interaction = (
        manipulation_marked
        - manipulation_clean
    )

    pair_weights = (
        weights[:, 0]
        + weights[:, 1]
    ) / 2

    loss_interaction = (
        interaction.square().sum(dim=-1)
        * pair_weights
    ).mean()

    # Residual watermark-subspace energy.

    if bool(model.wise_ready.item()):

        flat_forensic = forensic.reshape(
            b * 4, -1
        )

        flat_z = z.reshape(
            b * 4, -1
        )

        remaining = (
            flat_forensic
            @ model.watermark_basis
        ).square().sum(dim=1)

        feature_energy = (
            flat_z.square().sum(dim=1)
            .clamp_min(1e-6)
        )

        loss_separation = (
            remaining / feature_energy
        ).mean()

    else:

        loss_separation = auth.new_tensor(0.0)

    # Smooth maximum risk over manipulation ×
    # watermark-family groups present in the minibatch.

    pair_losses = auth_losses.mean(
        dim=1
    )

    unique, inverse = torch.unique(
        group_ids,
        return_inverse=True
    )

    sums = torch.zeros(
        len(unique),
        device=auth.device
    ).scatter_add(
        0, inverse, pair_losses
    )

    counts = torch.zeros_like(
        sums
    ).scatter_add(
        0,
        inverse,
        torch.ones_like(pair_losses)
    )

    group_risks = (
        sums / counts.clamp_min(1)
    )

    tau = CFG["robust_temperature"]

    loss_robust = tau * (
        torch.logsumexp(
            group_risks / tau,
            dim=0
        )
        - math.log(len(unique))
    )

    total = (
        loss_auth

        + CFG["lambda_watermark"]
        * loss_watermark

        + CFG["lambda_counterfactual"]
        * loss_counterfactual

        + CFG["lambda_interaction"]
        * loss_interaction

        + CFG["lambda_separation"]
        * loss_separation

        + CFG["lambda_robust"]
        * loss_robust
    )

    components = {
        "loss_total": total,
        "loss_auth": loss_auth,
        "loss_watermark": loss_watermark,
        "loss_counterfactual": loss_counterfactual,
        "loss_interaction": loss_interaction,
        "loss_separation": loss_separation,
        "loss_robust": loss_robust
    }

    return total, components


# ------------------------------------------------------------
# 8. GPU training epoch
# ------------------------------------------------------------

def train_epoch(
    model,
    records,
    optimizer,
    device,
    epoch,
    pair_lookup,
    group_lookup
):

    model.train()

    loader = baseline.make_loader(
        records["train"],
        "train",
        True,
        epoch,
        CFG["seed"]
    )

    sums = defaultdict(float)

    processed = 0

    epoch_start = time.time()

    torch.cuda.reset_peak_memory_stats()

    for batch_index, batch in enumerate(
        loader,
        start=1
    ):

        images, weights, pair_ids, methods, strengths = batch

        x, b, slots = baseline.normalize_gpu(
            images,
            device
        )

        assert slots == 4

        weights = weights.to(
            device,
            non_blocking=True
        )

        group_ids = torch.tensor([
            group_lookup[
                (
                    pair_lookup[pair_id]["manipulation"],
                    wm.METHODS[method]
                )
            ]
            for pair_id, method in zip(
                pair_ids, methods
            )
        ], dtype=torch.long, device=device)

        optimizer.zero_grad(
            set_to_none=True
        )

        output = model.forward_all(x)

        loss, components = calculate_loss(
            model,
            output,
            weights,
            group_ids
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite proposed-model loss"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        for key, value in components.items():

            sums[key] += (
                float(value.detach().item()) * b
            )

        sums["mean_projection_gate"] += (
            float(
                output["gates"]
                .detach().mean().item()
            ) * b
        )

        sums["mean_spatial_fusion_weight"] += (
            float(
                output["fusion_weights"][:, 0]
                .detach().mean().item()
            ) * b
        )

        processed += b

        if (
            batch_index % 100 == 0
            or batch_index == len(loader)
        ):

            elapsed = time.time() - epoch_start

            speed = processed / max(
                elapsed, 1e-6
            )

            remaining = (
                len(loader.dataset) - processed
            ) / max(speed, 1e-6)

            print(
                f"Epoch {epoch + 1:02d} | "
                f"Batch {batch_index:4d}/{len(loader)} | "
                f"Total {sums['loss_total']/processed:.5f} | "
                f"Auth {sums['loss_auth']/processed:.5f} | "
                f"{speed:.2f} pairs/sec | "
                f"ETA {remaining/60:.1f} min",
                flush=True
            )

    assert processed == len(
        records["train"]
    )

    metrics = {
        key: value / processed
        for key, value in sums.items()
    }

    metrics.update({
        "training_pairs": processed,
        "training_minutes": round(
            (time.time() - epoch_start) / 60,
            3
        ),
        "peak_gpu_allocated_gib": round(
            torch.cuda.max_memory_allocated()
            / 1024**3,
            3
        )
    })

    return metrics


# ------------------------------------------------------------
# 9. Matched validation evaluation
# ------------------------------------------------------------

@torch.inference_mode()
def validate(
    model,
    records,
    device,
    pair_lookup
):

    model.eval()

    loader = baseline.make_loader(
        records["val"],
        "val",
        True,
        0,
        CFG["seed"]
    )

    predictions = []

    watermark_labels = []
    watermark_scores = []
    watermark_weights = []

    gate_values = []

    for batch in loader:

        images, weights, ids, methods, strengths = batch

        x, b, slots = baseline.normalize_gpu(
            images,
            device
        )

        assert slots == 4

        output = model.forward_all(x)

        auth = torch.sigmoid(
            output["auth_logits"]
        ).reshape(b, 4).cpu().numpy()

        marks = torch.sigmoid(
            output["watermark_logits"]
        ).reshape(b, 4).cpu().numpy()

        gate_values.append(
            output["gates"].mean(
                dim=1
            ).cpu().numpy()
        )

        w = weights.numpy()

        assert np.isfinite(auth).all()
        assert np.isfinite(marks).all()

        watermark_labels.extend(
            np.tile(
                [0, 0, 1, 1],
                b
            ).tolist()
        )

        watermark_scores.extend(
            marks.reshape(-1).tolist()
        )

        watermark_weights.extend(
            w.reshape(-1).tolist()
        )

        for i in range(b):

            metadata = pair_lookup[ids[i]]

            predictions.append({
                "pair_id": ids[i],
                "source_group": metadata["source_group"],
                "manipulation_method": metadata["manipulation"],
                "watermark_method": methods[i],
                "watermark_strength": int(strengths[i]),

                "real_weight": float(w[i, 0]),
                "fake_weight": float(w[i, 1]),

                "real_clean_score": float(auth[i, 0]),
                "fake_clean_score": float(auth[i, 1]),
                "real_marked_score": float(auth[i, 2]),
                "fake_marked_score": float(auth[i, 3]),

                "real_clean_wm_score": float(marks[i, 0]),
                "fake_clean_wm_score": float(marks[i, 1]),
                "real_marked_wm_score": float(marks[i, 2]),
                "fake_marked_wm_score": float(marks[i, 3])
            })

    df = pd.DataFrame(predictions)

    assert df["pair_id"].is_unique

    assert len(df) == len(
        records["val"]
    )

    clean_auc = baseline.condition_auc(
        df,
        marked=False
    )

    marked_auc = baseline.condition_auc(
        df,
        marked=True
    )

    by_method = {
        method: baseline.condition_auc(
            subset,
            marked=True
        )
        for method, subset in df.groupby(
            "watermark_method"
        )
    }

    real_drift = np.average(
        np.abs(
            df["real_clean_score"]
            - df["real_marked_score"]
        ),
        weights=df["real_weight"]
    )

    fake_drift = np.average(
        np.abs(
            df["fake_clean_score"]
            - df["fake_marked_score"]
        ),
        weights=df["fake_weight"]
    )

    metrics = {
        "val_auc_clean": clean_auc,
        "val_auc_marked": marked_auc,
        "val_auc_mean": (
            clean_auc + marked_auc
        ) / 2,
        "val_worst_watermark_method_auc": min(
            by_method.values()
        ),
        "val_auc_by_watermark_method": by_method,
        "val_watermark_detection_auc": float(
            roc_auc_score(
                watermark_labels,
                watermark_scores,
                sample_weight=watermark_weights
            )
        ),
        "val_counterfactual_prediction_drift": float(
            (real_drift + fake_drift) / 2
        ),
        "val_mean_projection_gate": float(
            np.concatenate(
                gate_values
            ).mean()
        ),
        "validation_pairs": len(df)
    }

    return metrics, df


# ------------------------------------------------------------
# 10. Main execution and checkpoint recovery
# ------------------------------------------------------------

def main():

    save_report()

    try:

        heading(
            "CAUSALMARK-NET | STEP 08"
        )

        assert torch.cuda.is_available()

        device = torch.device("cuda:0")

        baseline.set_seed(
            CFG["seed"]
        )

        # Verify that both baseline runs completed.

        previous = json.loads(
            (
                REPORTS
                / "step07_baseline_report.json"
            ).read_text(encoding="utf-8")
        )

        assert previous["status"] == (
            "STEP07_COMPLETED"
        )

        assert not previous["errors"]

        for name in [
            "B01_ResNet18_Clean",
            "B02_ResNet18_Augmented"
        ]:

            model_info = previous["models"][name]

            assert model_info["status"] in {
                "COMPLETED",
                "ALREADY_COMPLETED"
            }

            assert baseline.sha256_file(
                Path(model_info["best_checkpoint"])
            ) == model_info[
                "best_checkpoint_sha256"
            ]

        baseline_protocol_path = (
            CONFIGS / "step07_baseline_protocol.json"
        )

        baseline_protocol = json.loads(
            baseline_protocol_path.read_text(
                encoding="utf-8"
            )
        )

        assert baseline_protocol["signature"] == (
            previous["protocol_signature"]
        )

        assert baseline.sha256_file(
            Path(baseline.__file__)
        ) == baseline_protocol[
            "training_script_sha256"
        ]

        assert baseline.sha256_file(
            Path(previous["validation_panel"])
        ) == baseline_protocol[
            "validation_panel_sha256"
        ]

        assert CFG["batch_pairs"] == (
            baseline.CFG["batch_pairs"]
        )

        # Reuse the exact Step 07 data reader.

        records, step06 = (
            baseline.load_development_data()
        )

        # Independently verify the validation intervention
        # assignments against the stored Step 07 panel.

        panel = pd.read_csv(
            previous["validation_panel"],
            dtype=str,
            keep_default_na=False
        ).set_index("pair_id")

        assert set(panel.index) == {
            row["pair_id"]
            for row in records["val"]
        }

        for row in records["val"]:

            condition = row["conditions"][
                row["offset"]
            ]

            stored = panel.loc[
                row["pair_id"]
            ]

            assert stored["quad_id"] == (
                condition["quad_id"]
            )

            assert stored["seed_hex"] == (
                f"{condition['seed']:016x}"
            )

        pair_lookup = {
            row["pair_id"]: row
            for split in ["train", "val"]
            for row in records[split]
        }

        manipulation_methods = sorted({
            row["manipulation"]
            for row in records["train"]
        })

        families = sorted({
            wm.METHODS[method]
            for method in wm.SEEN_METHODS
        })

        group_lookup = {
            item: index
            for index, item in enumerate([
                (manipulation, family)
                for manipulation in manipulation_methods
                for family in families
            ])
        }

        calibration = build_calibration_panel(
            records
        )

        assert report["wise_calibration"]["manifest_sha256"] == "f1b9aae5908e31b7282240a3b2c822a0b0b85fa75c6ee4afea6a907abf7c430d", (
            "Calibration panel changed."
        )

        report["data"] = {
            "training_pairs": len(records["train"]),
            "validation_pairs": len(records["val"]),
            "robust_training_groups": len(group_lookup),
            "matched_validation_panel": True,
            "test_image_payloads_accessed": False,
            "external_image_payloads_accessed": False,
            "heldout_wavelet_training": False
        }

        report["baseline_reference"] = {
            name: previous["models"][name][
                "best_validation_metrics"
            ]
            for name in previous["models"]
        }

        report["hardware"] = {
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "pytorch": torch.__version__,
            "vram_gib": round(
                torch.cuda.get_device_properties(
                    0
                ).total_memory / 1024**3,
                3
            )
        }

        protocol = {
            "configuration": CFG,
            "step07_signature": (
                previous["protocol_signature"]
            ),
            "validation_panel_sha256": (
                baseline_protocol[
                    "validation_panel_sha256"
                ]
            ),
            "step06_protocol_sha256": (
                step06["output_sha256"]["protocol"]
            ),
            "calibration_panel_sha256": (
                report["wise_calibration"][
                    "manifest_sha256"
                ]
            ),
            "training_script_sha256": (
                baseline.sha256_file(
                    Path(__file__)
                )
            ),
            "model_selection_metric": (
                "MEAN_CLEAN_MARKED_VALIDATION_AUC"
            )
        }

        signature = hashlib.sha256(
            json.dumps(
                protocol,
                sort_keys=True
            ).encode()
        ).hexdigest()

        protocol["signature"] = signature

        protocol_path = (
            CONFIGS / "step28r_seed2026_V4_EfficientNet_ForgeryPreserving_protocol.json"
        )

        if protocol_path.exists():

            assert json.loads(
                protocol_path.read_text(
                    encoding="utf-8"
                )
            ) == protocol, (
                "Existing Step 08 protocol differs."
            )

        else:

            baseline.atomic_json(
                protocol,
                protocol_path
            )

        report["protocol_signature"] = signature

        save_report()

        # ----------------------------------------------------
        # Model and optimizer
        # ----------------------------------------------------

        baseline.set_seed(
            CFG["seed"]
        )

        model = CausalMarkNet(
            dimension=CFG["embedding_dimension"],
            rank=CFG["watermark_subspace_rank"],
            pretrained=True
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=CFG["learning_rate"],
            weight_decay=CFG["weight_decay"]
        )

        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=CFG["max_epochs"],
                eta_min=CFG["minimum_learning_rate"]
            )
        )

        report["model"] = {
            "name": "CausalMark-Net",
            "total_parameters": sum(
                p.numel()
                for p in model.parameters()
            ),
            "trainable_parameters": sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            ),
            "spectral_branch": True,
            "spatial_branch": True,
            "WISE": True,
            "AFSP": True,
            "CFIL": True
        }

        last_path = CHECKPOINTS / "last.pt"
        best_path = CHECKPOINTS / "best.pt"

        history_path = RESULTS / "training_history.csv"

        predictions_path = (
            RESULTS
            / "best_validation_predictions.csv"
        )

        history = []

        start_epoch = 0
        best_auc = -1.0
        best_epoch = -1
        best_metrics = None
        patience_counter = 0
        completed = False

        if last_path.exists():

            checkpoint = torch.load(
                last_path,
                map_location="cpu",
                weights_only=False
            )

            assert checkpoint["signature"] == signature

            model.load_state_dict(
                checkpoint["model"]
            )

            optimizer.load_state_dict(
                checkpoint["optimizer"]
            )

            scheduler.load_state_dict(
                checkpoint["scheduler"]
            )

            history = checkpoint["history"]

            start_epoch = checkpoint["next_epoch"]
            best_auc = checkpoint["best_auc"]
            best_epoch = checkpoint["best_epoch"]
            best_metrics = checkpoint["best_metrics"]

            patience_counter = checkpoint[
                "patience_counter"
            ]

            completed = checkpoint["completed"]

            torch.set_rng_state(
                checkpoint["rng_state"]
            )

            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_state"]
            )

            print(
                f"RESUMING FROM EPOCH {start_epoch + 1}",
                flush=True
            )

        else:

            heading(
                "INITIAL TRAINING-ONLY WISE CALIBRATION"
            )

            report["initial_wise"] = fit_wise(
                model,
                calibration,
                device
            )

            # Gradient and projection smoke test.
            # No optimizer update is performed here.

            smoke_loader = baseline.make_loader(
                calibration,
                "val",
                True,
                0,
                CFG["seed"]
            )

            batch = next(
                iter(smoke_loader)
            )

            images, weights, ids, methods, _ = batch

            x, b, slots = baseline.normalize_gpu(
                images,
                device
            )

            model.eval()

            output = model.forward_all(x)

            groups = torch.tensor([
                group_lookup[
                    (
                        pair_lookup[pair_id]["manipulation"],
                        wm.METHODS[method]
                    )
                ]
                for pair_id, method in zip(ids, methods)
            ], device=device)

            loss, components = calculate_loss(
                model,
                output,
                weights.to(device),
                groups
            )

            assert torch.isfinite(loss)

            assert (
                output["gates"].min() >= 0
            )

            assert (
                output["gates"].max() <= 1
            )

            raw_norm = output[
                "raw_features"
            ].norm(dim=1)

            projected_norm = output[
                "forensic_features"
            ].norm(dim=1)

            assert torch.all(
                projected_norm
                <= raw_norm + 1e-4
            )

            loss.backward()

            for parameter in model.parameters():

                if parameter.grad is not None:

                    assert torch.isfinite(
                        parameter.grad
                    ).all()

            optimizer.zero_grad(
                set_to_none=True
            )

            report["smoke_test"] = {
                "status": "PASSED",
                "gpu_forward": True,
                "gpu_backward": True,
                "gate_bounds_verified": True,
                "sample_projection_nonexpansiveness_verified": True,
                "finite_gradient_check": True,
                "loss_components": {
                    key: float(value.item())
                    for key, value in components.items()
                }
            }

            del output, loss, components
            del x, images, weights
            del smoke_loader, batch

            torch.cuda.empty_cache()

            save_report()

            print(
                "PROPOSED MODEL GPU SMOKE TEST PASSED",
                flush=True
            )

        # ----------------------------------------------------
        # Training loop
        # ----------------------------------------------------

        if not completed:

            for epoch in range(
                start_epoch,
                CFG["max_epochs"]
            ):

                heading(
                    f"CAUSALMARK-NET | "
                    f"EPOCH {epoch + 1}/{CFG['max_epochs']}"
                )

                train_metrics = train_epoch(
                    model,
                    records,
                    optimizer,
                    device,
                    epoch,
                    pair_lookup,
                    group_lookup
                )

                # Re-estimate WISE using only the training
                # calibration panel and the updated encoder.

                wise_stats = fit_wise(
                    model,
                    calibration,
                    device
                )

                val_metrics, predictions = validate(
                    model,
                    records,
                    device,
                    pair_lookup
                )

                score = val_metrics[
                    "val_auc_mean"
                ]

                assert np.isfinite(score)

                row = {
                    "epoch": epoch + 1,
                    "learning_rate": (
                        optimizer.param_groups[0]["lr"]
                    ),
                    **train_metrics,
                    **{
                        key: value
                        for key, value in val_metrics.items()
                        if not isinstance(value, dict)
                    },
                    "wise_subspace_energy_ratio": (
                        wise_stats["subspace_energy_ratio"]
                    ),
                    "wise_orthogonality_error": (
                        wise_stats["orthogonality_error"]
                    )
                }

                history.append(row)

                improvement = (
                    score > best_auc
                    + CFG["minimum_improvement"]
                )

                if improvement:

                    best_auc = score
                    best_epoch = epoch
                    best_metrics = val_metrics

                    patience_counter = 0

                    baseline.atomic_torch_save({
                        "model_name": "CausalMark-Net",
                        "configuration": CFG,
                        "signature": signature,
                        "model": model.state_dict(),
                        "epoch": epoch + 1,
                        "validation_metrics": val_metrics,
                        "wise_statistics": wise_stats
                    }, best_path)

                    baseline.atomic_csv(
                        predictions,
                        predictions_path
                    )

                    print(
                        "BEST PROPOSED MODEL SAVED",
                        flush=True
                    )

                else:

                    patience_counter += 1

                scheduler.step()

                completed = (
                    epoch + 1 == CFG["max_epochs"]
                    or patience_counter >= CFG["patience"]
                )

                baseline.atomic_torch_save({
                    "model_name": "CausalMark-Net",
                    "signature": signature,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "next_epoch": epoch + 1,
                    "history": history,
                    "best_auc": best_auc,
                    "best_epoch": best_epoch,
                    "best_metrics": best_metrics,
                    "patience_counter": patience_counter,
                    "rng_state": torch.get_rng_state(),
                    "cuda_rng_state": (
                        torch.cuda.get_rng_state_all()
                    ),
                    "completed": completed
                }, last_path)

                baseline.atomic_csv(
                    pd.DataFrame(history),
                    history_path
                )

                report["history"] = history

                report["epochs_completed"] = len(
                    history
                )

                report["best_epoch"] = (
                    best_epoch + 1
                )

                report["best_validation_metrics"] = (
                    best_metrics
                )

                report["latest_wise_statistics"] = (
                    wise_stats
                )

                save_report()

                print(
                    f"Clean AUC:       "
                    f"{val_metrics['val_auc_clean']:.5f}"
                )

                print(
                    f"Marked AUC:      "
                    f"{val_metrics['val_auc_marked']:.5f}"
                )

                print(
                    f"Mean AUC:        "
                    f"{score:.5f}"
                )

                print(
                    f"Watermark AUC:   "
                    f"{val_metrics['val_watermark_detection_auc']:.5f}"
                )

                print(
                    f"Prediction drift:"
                    f" {val_metrics['val_counterfactual_prediction_drift']:.6f}"
                )

                print(
                    f"Mean AFSP gate:  "
                    f"{val_metrics['val_mean_projection_gate']:.5f}"
                )

                print(
                    f"Peak GPU memory: "
                    f"{train_metrics['peak_gpu_allocated_gib']:.3f} GiB",
                    flush=True
                )

                if completed:

                    print(
                        "PROPOSED MODEL TRAINING COMPLETED",
                        flush=True
                    )

                    break

        # ----------------------------------------------------
        # Final verification
        # ----------------------------------------------------

        assert completed
        assert best_path.exists()
        assert predictions_path.exists()

        best = torch.load(
            best_path,
            map_location="cpu",
            weights_only=False
        )

        assert best["signature"] == signature

        assert best["epoch"] == (
            best_epoch + 1
        )

        model.load_state_dict(
            best["model"]
        )

        assert model.wise_ready.item()

        basis = model.watermark_basis.cpu()

        orth_error = float(
            (
                basis.T @ basis
                - torch.eye(model.rank)
            ).abs().max().item()
        )

        assert orth_error < 1e-4

        report["epochs_completed"] = len(history)
        report["history"] = history
        report["best_epoch"] = best_epoch + 1
        report["best_validation_metrics"] = best_metrics

        reference = previous["models"][
            "B02_ResNet18_Augmented"
        ]["best_validation_metrics"]

        report["validation_comparison"] = {
            "proposed_minus_augmented_mean_auc": (
                best_metrics["val_auc_mean"]
                - reference["val_auc_mean"]
            ),
            "proposed_minus_augmented_marked_auc": (
                best_metrics["val_auc_marked"]
                - reference["val_auc_marked"]
            ),
            "proposed_minus_augmented_worst_method_auc": (
                best_metrics[
                    "val_worst_watermark_method_auc"
                ]
                - reference[
                    "val_worst_watermark_method_auc"
                ]
            )
        }

        report["outputs"] = {
            "best_checkpoint": str(best_path),
            "last_checkpoint": str(last_path),
            "training_history": str(history_path),
            "validation_predictions": str(predictions_path),
            "protocol": str(protocol_path),
            "training_script": str(Path(__file__))
        }

        report["output_sha256"] = {
            key: baseline.sha256_file(
                Path(filename)
            )
            for key, filename in report["outputs"].items()
        }

        report["scientific_constraints"] = {
            "matched_baseline_training_schedule": True,
            "matched_validation_panel": True,
            "matched_selection_metric": True,
            "WISE_estimated_from_training_interventions_only": True,
            "AFSP_gates_bounded": True,
            "CFIL_factorial_interaction_implemented": True,
            "minibatch_group_robust_risk_implemented": True,
            "watermark_and_authenticity_heads_implemented": True,
            "test_image_payloads_accessed": False,
            "external_image_payloads_accessed": False,
            "heldout_wavelet_family_used_for_training": False,
            "test_threshold_tuning_performed": False,
            "causal_identification_certified": False,
            "multiple_seed_validation_completed": False
        }

        report["status"] = "STEP18_EXPERIMENT_COMPLETED"

    except KeyboardInterrupt:

        report["status"] = "PAUSED_BY_USER"

    except Exception as exc:

        report["status"] = "STOPPED_WITH_ERROR"

        report["errors"].append(
            repr(exc)
        )

        report["error_traceback"] = (
            traceback.format_exc()
        )

        print(
            report["error_traceback"],
            flush=True
        )

    finally:

        save_report()

        heading(
            "STEP 08 EXECUTION SUMMARY"
        )

        print("Status:", report["status"])

        print(
            "Best epoch:",
            report.get("best_epoch")
        )

        print(
            json.dumps(
                report.get(
                    "best_validation_metrics",
                    {}
                ),
                indent=4
            )
        )

        print(
            "Elapsed minutes:",
            report["elapsed_minutes"]
        )

        print(
            "Report:", OUTPUT,
            flush=True
        )


if __name__ == "__main__":

    import multiprocessing

    multiprocessing.freeze_support()

    main()
