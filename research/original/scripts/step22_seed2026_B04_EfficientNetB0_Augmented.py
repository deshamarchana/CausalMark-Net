
import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import cv2
import json
import time
import random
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
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import roc_auc_score

import cwib_watermarks_v1 as wm

ROOT = Path(r"E:\CausalMark_Net")

REPORTS = ROOT / "reports"
SPLITS = ROOT / "splits"
RESULTS = Path('E:\\CausalMark_Net\\results\\step22_seed2026\\B04_EfficientNetB0_Augmented')
CHECKPOINTS = Path('E:\\CausalMark_Net\\checkpoints\\step22_seed2026\\B04_EfficientNetB0_Augmented')
CONFIGS = ROOT / "configs"

OUTPUT = REPORTS / "step22_seed2026_B04_EfficientNetB0_Augmented_report.json"

for directory in [
    REPORTS, RESULTS, CHECKPOINTS, CONFIGS
]:
    directory.mkdir(parents=True, exist_ok=True)

CFG = {
    "seed": 2026,
    "image_size": 256,
    "batch_pairs": 8,
    "num_workers": 2,
    "max_epochs": 12,
    "early_stopping_patience": 4,
    "learning_rate": 0.0001,
    "minimum_learning_rate": 0.000001,
    "weight_decay": 0.0001,
    "minimum_auc_improvement": 0.0001,
    "pretrained_weights": 'EfficientNet_B0_Weights.IMAGENET1K_V1',
    "precision": "FP32",
    "backbone": 'EfficientNet-B0',
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "models": ["B04_EfficientNetB0_Augmented"]
}

cv2.setNumThreads(1)

START = time.time()

report = {
    "project": "CausalMark-Net",
    "step": "07",
    "status": "RUNNING",
    "timestamp": datetime.now().isoformat(),
    "configuration": CFG,
    "models": {},
    "errors": [],
    "warnings": []
}


# ------------------------------------------------------------
# 1. Utility functions
# ------------------------------------------------------------

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def atomic_json(data, path):

    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(data, indent=4, default=str),
        encoding="utf-8"
    )

    os.replace(temp, path)


def atomic_csv(dataframe, path):

    temp = path.with_suffix(".tmp")

    dataframe.to_csv(temp, index=False)

    os.replace(temp, path)


def atomic_torch_save(data, path):

    temp = path.with_suffix(".tmp")

    torch.save(data, temp)

    os.replace(temp, path)


def save_report():

    report["elapsed_minutes"] = round(
        (time.time() - START) / 60, 3
    )

    atomic_json(report, OUTPUT)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def heading(text):

    print("\n" + "=" * 75)
    print(text)
    print("=" * 75, flush=True)


# ------------------------------------------------------------
# 2. Load and validate development data only
# ------------------------------------------------------------

def load_development_data():

    previous = json.loads(
        (REPORTS / "step06_cwib_report.json")
        .read_text(encoding="utf-8")
    )

    assert previous["status"] == "STEP06_COMPLETED"
    assert not previous["errors"]

    # Verify the exact outputs created by Step 06.

    for key, filename in previous["outputs"].items():

        path = Path(filename)

        assert path.exists(), path

        assert sha256_file(path) == (
            previous["output_sha256"][key]
        ), key

    base_path = Path(
        previous["outputs"]["base_pair_manifest"]
    )

    quad_path = Path(
        previous["outputs"]["quadruplet_manifest"]
    )

    base = pd.read_csv(
        base_path,
        dtype=str,
        keep_default_na=False
    )

    # Test metadata is used only to verify partition separation.
    # No test image payload is opened.

    train_groups = set(
        base.loc[
            base["split"] == "train",
            "source_group"
        ]
    )

    val_groups = set(
        base.loc[
            base["split"] == "val",
            "source_group"
        ]
    )

    test_groups = set(
        base.loc[
            base["split"] == "test",
            "source_group"
        ]
    )

    assert not train_groups & val_groups
    assert not train_groups & test_groups
    assert not val_groups & test_groups

    base = base[
        base["split"].isin(["train", "val"])
    ].copy()

    assert base["pair_id"].is_unique

    columns = [
        "quad_id",
        "pair_id",
        "split",
        "watermark_method",
        "watermark_strength",
        "watermark_regime",
        "seed_hex"
    ]

    chunks = []

    for chunk in pd.read_csv(
        quad_path,
        usecols=columns,
        dtype=str,
        chunksize=50000,
        keep_default_na=False
    ):

        chunks.append(
            chunk[
                chunk["split"].isin(
                    ["train", "val"]
                )
            ].copy()
        )

    quads = pd.concat(
        chunks,
        ignore_index=True
    )

    assert set(
        quads["watermark_regime"]
    ) == {"SEEN_FAMILY"}

    assert set(
        quads["watermark_method"]
    ) == set(wm.SEEN_METHODS)

    assert not (
        set(quads["watermark_method"])
        & set(wm.HELDOUT_METHODS)
    )

    conditions = [
        (method, strength)
        for method in wm.SEEN_METHODS
        for strength in wm.STRENGTHS
    ]

    condition_count = len(conditions)

    grid = defaultdict(dict)

    for row in quads.itertuples(index=False):

        key = (
            row.watermark_method,
            int(row.watermark_strength)
        )

        assert key not in grid[row.pair_id]

        grid[row.pair_id][key] = {
            "quad_id": row.quad_id,
            "method": row.watermark_method,
            "strength": int(
                row.watermark_strength
            ),
            "seed": int(row.seed_hex, 16)
        }

    expected_pairs = set(
        base["pair_id"]
    )

    assert set(grid) == expected_pairs

    for pair_id, items in grid.items():

        assert set(items) == set(conditions)

    records = {}

    for split in ["train", "val"]:

        subset = base[
            base["split"] == split
        ].copy()

        # Normalize duplicate-aware weights separately
        # for the authentic and manipulated classes.

        for label in ["real", "fake"]:

            weights = subset[
                f"{label}_auth_weight"
            ].astype(float)

            assert np.isfinite(weights).all()
            assert (weights > 0).all()

            subset[f"{label}_weight"] = (
                weights * len(subset)
                / weights.sum()
            )

        split_records = []

        # Allocate watermark conditions evenly within
        # each manipulation category.

        for manipulation, part in subset.groupby(
            "method"
        ):

            part = part.copy()

            part["_rank"] = part["pair_id"].map(
                lambda x: wm.stable_seed(
                    "CWIB_PANEL_V1",
                    split,
                    x
                )
            )

            part = part.sort_values("_rank")

            for index, row in enumerate(
                part.itertuples(index=False)
            ):

                split_records.append({
                    "pair_id": row.pair_id,
                    "source_group": row.source_group,
                    "manipulation": row.method,
                    "real_path": row.real_path,
                    "fake_path": row.fake_path,
                    "real_weight": float(
                        row.real_weight
                    ),
                    "fake_weight": float(
                        row.fake_weight
                    ),
                    "offset": (
                        index % condition_count
                    ),
                    "conditions": [
                        grid[row.pair_id][c]
                        for c in conditions
                    ]
                })

        records[split] = sorted(
            split_records,
            key=lambda x: x["pair_id"]
        )

    report["data"] = {
        "train_pairs": len(records["train"]),
        "validation_pairs": len(records["val"]),
        "train_source_groups": len(train_groups),
        "validation_source_groups": len(val_groups),
        "test_metadata_source_groups": len(test_groups),
        "conditions_per_pair": condition_count,
        "training_schedule": (
            "ONE_ROTATING_CONDITION_PER_PAIR_PER_EPOCH"
        ),
        "validation_schedule": (
            "ONE_FIXED_CONDITION_PER_PAIR"
        ),
        "external_payloads_accessed": False,
        "test_payloads_accessed": False,
        "heldout_watermarks_used": False
    }

    return records, previous


# ------------------------------------------------------------
# 3. On-demand CWIB training dataset
# ------------------------------------------------------------

class CWIBDataset(Dataset):

    def __init__(
        self,
        records,
        split,
        augmented,
        epoch=0
    ):

        self.records = records
        self.split = split
        self.augmented = augmented
        self.epoch = epoch

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        row = self.records[index]

        real = wm.load_rgb(
            row["real_path"]
        )

        fake = wm.load_rgb(
            row["fake_path"]
        )

        selected = (
            row["offset"] +
            (
                self.epoch
                if self.split == "train"
                else 0
            )
        ) % len(row["conditions"])

        condition = row["conditions"][selected]

        assert condition["method"] in (
            wm.SEEN_METHODS
        )

        if self.augmented:

            images = wm.make_quadruplet(
                real,
                fake,
                condition["method"],
                condition["strength"],
                condition["seed"]
            )

            weights = [
                row["real_weight"],
                row["fake_weight"],
                row["real_weight"],
                row["fake_weight"]
            ]

        else:

            images = (real, fake)

            weights = [
                row["real_weight"],
                row["fake_weight"]
            ]

        x = torch.from_numpy(
            np.stack(images, axis=0)
        ).permute(0, 3, 1, 2).contiguous()

        w = torch.tensor(
            weights,
            dtype=torch.float32
        )

        return (
            x,
            w,
            row["pair_id"],
            condition["method"],
            condition["strength"]
        )


def make_loader(
    records,
    split,
    augmented,
    epoch,
    seed
):

    dataset = CWIBDataset(
        records=records,
        split=split,
        augmented=augmented,
        epoch=epoch
    )

    generator = torch.Generator()

    generator.manual_seed(
        seed + 1009 * epoch
        + (0 if split == "train" else 500000)
    )

    kwargs = {
        "dataset": dataset,
        "batch_size": CFG["batch_pairs"],
        "shuffle": split == "train",
        "num_workers": CFG["num_workers"],
        "pin_memory": True,
        "drop_last": False,
        "generator": generator
    }

    if CFG["num_workers"] > 0:

        kwargs["prefetch_factor"] = 2
        kwargs["persistent_workers"] = False

    return DataLoader(**kwargs)


# ------------------------------------------------------------
# 4. GPU preprocessing and model construction
# ------------------------------------------------------------

def normalize_gpu(images, device):

    batch_size, slots, c, h, w = images.shape

    x = images.reshape(
        batch_size * slots,
        c, h, w
    )

    x = x.to(
        device,
        non_blocking=True
    ).float().div_(255.0)

    mean = torch.tensor(
        [0.485, 0.456, 0.406],
        device=device
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225],
        device=device
    ).view(1, 3, 1, 1)

    x.sub_(mean).div_(std)

    return x, batch_size, slots


def create_model(device):

    from torchvision.models import (
        efficientnet_b0,
        EfficientNet_B0_Weights
    )

    model = efficientnet_b0(
        weights=EfficientNet_B0_Weights.IMAGENET1K_V1
    )

    input_features = model.classifier[-1].in_features

    model.classifier[-1] = nn.Linear(
        input_features,
        1
    )

    return model.to(device)



def weighted_loss(logits, weights):

    slots = logits.shape[1]

    assert slots in [2, 4]

    labels = torch.tensor(
        [0.0, 1.0],
        device=logits.device
    ).repeat(slots // 2)

    labels = labels.unsqueeze(0).expand_as(
        logits
    )

    losses = (
        F.binary_cross_entropy_with_logits(
            logits,
            labels,
            reduction="none"
        )
    )

    return (
        losses * weights
    ).mean()


# ------------------------------------------------------------
# 5. Training and fixed-panel validation
# ------------------------------------------------------------

def train_epoch(
    model,
    loader,
    optimizer,
    device,
    epoch
):

    model.train()

    running_loss = 0.0
    processed = 0

    epoch_start = time.time()

    torch.cuda.reset_peak_memory_stats()

    for batch_index, batch in enumerate(
        loader, start=1
    ):

        images, weights, _, _, _ = batch

        x, batch_size, slots = normalize_gpu(
            images,
            device
        )

        weights = weights.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(x).reshape(
            batch_size, slots
        )

        loss = weighted_loss(
            logits,
            weights
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite training loss"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        running_loss += (
            float(loss.detach().item())
            * batch_size
        )

        processed += batch_size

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
                f"Loss {running_loss / processed:.5f} | "
                f"{speed:.2f} pairs/sec | "
                f"ETA {remaining / 60:.1f} min",
                flush=True
            )

    return {
        "train_loss": running_loss / processed,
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
    }


def condition_auc(predictions, marked):

    real_col = (
        "real_marked_score"
        if marked else "real_clean_score"
    )

    fake_col = (
        "fake_marked_score"
        if marked else "fake_clean_score"
    )

    n = len(predictions)

    labels = np.concatenate([
        np.zeros(n),
        np.ones(n)
    ])

    scores = np.concatenate([
        predictions[real_col].to_numpy(),
        predictions[fake_col].to_numpy()
    ])

    weights = np.concatenate([
        predictions["real_weight"].to_numpy(),
        predictions["fake_weight"].to_numpy()
    ])

    return float(
        roc_auc_score(
            labels,
            scores,
            sample_weight=weights
        )
    )


@torch.inference_mode()
def validate(
    model,
    loader,
    device
):

    model.eval()

    rows = []

    for batch_index, batch in enumerate(
        loader, start=1
    ):

        images, weights, ids, methods, strengths = batch

        x, batch_size, slots = normalize_gpu(
            images,
            device
        )

        assert slots == 4

        scores = torch.sigmoid(
            model(x).reshape(
                batch_size, 4
            )
        ).cpu().numpy()

        assert np.isfinite(scores).all()

        weights = weights.numpy()

        for i in range(batch_size):

            rows.append({
                "pair_id": ids[i],
                "watermark_method": methods[i],
                "watermark_strength": int(
                    strengths[i]
                ),
                "real_weight": float(weights[i, 0]),
                "fake_weight": float(weights[i, 1]),
                "real_clean_score": float(
                    scores[i, 0]
                ),
                "fake_clean_score": float(
                    scores[i, 1]
                ),
                "real_marked_score": float(
                    scores[i, 2]
                ),
                "fake_marked_score": float(
                    scores[i, 3]
                )
            })

        if batch_index % 100 == 0:

            print(
                f"Validation: "
                f"{batch_index}/{len(loader)} batches",
                flush=True
            )

    predictions = pd.DataFrame(rows)

    assert predictions["pair_id"].is_unique

    clean_auc = condition_auc(
        predictions, marked=False
    )

    marked_auc = condition_auc(
        predictions, marked=True
    )

    by_method = {}

    for method, subset in predictions.groupby(
        "watermark_method"
    ):

        by_method[method] = condition_auc(
            subset,
            marked=True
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
        "validation_pairs": len(predictions)
    }

    return metrics, predictions


# ------------------------------------------------------------
# 6. Resumable model training
# ------------------------------------------------------------

def run_model(
    name,
    augmented,
    records,
    signature,
    device
):

    heading(name)

    model_dir = CHECKPOINTS
    model_dir.mkdir(parents=True, exist_ok=True)

    last_path = model_dir / "last.pt"
    best_path = model_dir / "best.pt"

    history_path = RESULTS / (
        name + "_history.csv"
    )

    best_predictions_path = RESULTS / (
        name + "_best_validation_predictions.csv"
    )

    set_seed(CFG["seed"])

    model = create_model(device)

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

    history = []

    start_epoch = 0

    best_auc = -1.0
    best_epoch = -1
    best_metrics = None
    no_improvement = 0

    if last_path.exists():

        checkpoint = torch.load(
            last_path,
            map_location="cpu",
            weights_only=False
        )

        assert (
            checkpoint["signature"] == signature
        ), "Checkpoint protocol mismatch"

        assert checkpoint["model_name"] == name

        model.load_state_dict(
            checkpoint["model"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler"]
        )

        start_epoch = checkpoint["next_epoch"]

        history = checkpoint["history"]
        best_auc = checkpoint["best_auc"]
        best_epoch = checkpoint["best_epoch"]
        best_metrics = checkpoint["best_metrics"]

        no_improvement = checkpoint[
            "no_improvement"
        ]

        if "rng_state" in checkpoint:

            torch.set_rng_state(
                checkpoint["rng_state"]
            )

        if "cuda_rng_state" in checkpoint:

            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_state"]
            )

        print(
            f"Resuming from epoch {start_epoch + 1}",
            flush=True
        )

        if checkpoint.get("completed", False):

            assert best_path.exists()
            assert best_predictions_path.exists()

            report["models"][name] = {
                "status": "ALREADY_COMPLETED",
                "epochs_completed": len(history),
                "best_epoch": best_epoch + 1,
                "best_validation_metrics": best_metrics,
                "best_checkpoint": str(best_path),
                "best_checkpoint_sha256": (
                    sha256_file(best_path)
                ),
                "history": str(history_path),
                "validation_predictions": str(
                    best_predictions_path
                )
            }

            save_report()

            del model, optimizer, scheduler
            torch.cuda.empty_cache()

            return

    history_df = pd.DataFrame(history)

    if len(history_df):

        atomic_csv(history_df, history_path)

    for epoch in range(
        start_epoch,
        CFG["max_epochs"]
    ):

        heading(
            f"{name} | "
            f"EPOCH {epoch + 1}/{CFG['max_epochs']}"
        )

        train_loader = make_loader(
            records["train"],
            "train",
            augmented,
            epoch,
            CFG["seed"]
        )

        validation_loader = make_loader(
            records["val"],
            "val",
            True,
            0,
            CFG["seed"]
        )

        learning_rate = optimizer.param_groups[0][
            "lr"
        ]

        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch
        )

        val_metrics, predictions = validate(
            model,
            validation_loader,
            device
        )

        score = val_metrics["val_auc_mean"]

        assert np.isfinite(score)

        row = {
            "epoch": epoch + 1,
            "learning_rate": learning_rate,
            **train_metrics,
            **{
                k: v
                for k, v in val_metrics.items()
                if not isinstance(v, dict)
            }
        }

        history.append(row)

        improved = (
            score >
            best_auc + CFG[
                "minimum_auc_improvement"
            ]
        )

        if improved:

            best_auc = score
            best_epoch = epoch
            best_metrics = val_metrics

            no_improvement = 0

            atomic_torch_save({
                "model_name": name,
                "signature": signature,
                "model": model.state_dict(),
                "epoch": epoch + 1,
                "validation_metrics": val_metrics
            }, best_path)

            atomic_csv(
                predictions,
                best_predictions_path
            )

            print(
                "BEST CHECKPOINT UPDATED",
                flush=True
            )

        else:

            no_improvement += 1

        scheduler.step()

        completed = (
            epoch + 1 == CFG["max_epochs"]
            or no_improvement >= CFG[
                "early_stopping_patience"
            ]
        )

        checkpoint = {
            "signature": signature,
            "model_name": name,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "next_epoch": epoch + 1,
            "history": history,
            "best_auc": best_auc,
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "no_improvement": no_improvement,
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all()
            ),
            "completed": completed
        }

        atomic_torch_save(
            checkpoint,
            last_path
        )

        atomic_csv(
            pd.DataFrame(history),
            history_path
        )

        report["models"][name] = {
            "status": (
                "COMPLETED"
                if completed else "TRAINING"
            ),
            "epochs_completed": epoch + 1,
            "best_epoch": best_epoch + 1,
            "best_validation_metrics": best_metrics,
            "latest_epoch_metrics": row,
            "best_checkpoint": str(best_path),
            "last_checkpoint": str(last_path),
            "history": str(history_path),
            "validation_predictions": str(
                best_predictions_path
            )
        }

        save_report()

        print(
            f"Validation clean AUC:  {val_metrics['val_auc_clean']:.5f}",
            flush=True
        )

        print(
            f"Validation marked AUC: {val_metrics['val_auc_marked']:.5f}",
            flush=True
        )

        print(
            f"Validation mean AUC:   {score:.5f}",
            flush=True
        )

        print(
            f"GPU peak memory: "
            f"{train_metrics['peak_gpu_allocated_gib']:.2f} GiB",
            flush=True
        )

        del train_loader, validation_loader

        if completed:

            print(
                f"{name}: TRAINING COMPLETED",
                flush=True
            )

            break

    assert best_path.exists()
    assert best_predictions_path.exists()

    report["models"][name].update({
        "status": "COMPLETED",
        "best_checkpoint_sha256": sha256_file(
            best_path
        )
    })

    save_report()

    del model, optimizer, scheduler

    torch.cuda.empty_cache()


# ------------------------------------------------------------
# 7. Main execution
# ------------------------------------------------------------

def main():

    save_report()

    try:

        heading(
            "CAUSALMARK-NET | STEP 07"
        )

        assert torch.cuda.is_available(), (
            "CUDA GPU must be available."
        )

        device = torch.device("cuda:0")

        report["hardware"] = {
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "vram_gib": round(
                torch.cuda.get_device_properties(
                    0
                ).total_memory / 1024**3,
                3
            ),
            "compute_capability": list(
                torch.cuda.get_device_capability(0)
            ),
            "precision": "FP32"
        }

        print(
            json.dumps(
                report["hardware"],
                indent=4
            ),
            flush=True
        )

        records, previous = (
            load_development_data()
        )

        # Save the fixed validation panel so that the
        # proposed model uses exactly the same observations.

        panel = []

        for row in records["val"]:

            item = row["conditions"][
                row["offset"]
            ]

            panel.append({
                "pair_id": row["pair_id"],
                "source_group": row["source_group"],
                "manipulation_method": row["manipulation"],
                "quad_id": item["quad_id"],
                "watermark_method": item["method"],
                "watermark_strength": item["strength"],
                "seed_hex": f"{item['seed']:016x}",
                "real_weight": row["real_weight"],
                "fake_weight": row["fake_weight"]
            })

        panel_path = SPLITS / (
            "step22_seed2026_B04_EfficientNetB0_Augmented_validation_panel.csv"
        )

        atomic_csv(
            pd.DataFrame(panel),
            panel_path
        )

        assert sha256_file(panel_path) == "f43b91c6fbf5b730c4066ed85aeca9187db3d0a20293501a4ab0ba6f850aefe3", (
            "Frozen validation panel changed."
        )

        protocol = {
            "configuration": CFG,
            "step06_protocol_sha256": (
                previous["output_sha256"]["protocol"]
            ),
            "base_manifest_sha256": (
                previous["output_sha256"][
                    "base_pair_manifest"
                ]
            ),
            "quadruplet_manifest_sha256": (
                previous["output_sha256"][
                    "quadruplet_manifest"
                ]
            ),
            "validation_panel_sha256": (
                sha256_file(panel_path)
            ),
            "training_script_sha256": sha256_file(
                Path(__file__)
            ),
            "selection_metric": (
                "MEAN_CLEAN_MARKED_VALIDATION_AUC"
            ),
            "test_evaluation": False,
            "training_seeds": [CFG["seed"]]
        }

        signature = hashlib.sha256(
            json.dumps(
                protocol,
                sort_keys=True
            ).encode()
        ).hexdigest()

        protocol["signature"] = signature

        protocol_path = CONFIGS / (
            "step22_seed2026_B04_EfficientNetB0_Augmented_protocol.json"
        )

        if protocol_path.exists():

            existing = json.loads(
                protocol_path.read_text(
                    encoding="utf-8"
                )
            )

            assert existing == protocol, (
                "Existing baseline protocol differs. "
                "Do not silently alter experiments."
            )

        else:

            atomic_json(
                protocol,
                protocol_path
            )

        report["protocol_signature"] = signature

        report["validation_panel"] = str(
            panel_path
        )

        save_report()

        # ----------------------------------------------------
        # GPU smoke test before expensive training
        # ----------------------------------------------------

        heading("GPU AND DATALOADER SMOKE TEST")

        loader = make_loader(
            records["train"],
            "train",
            True,
            0,
            CFG["seed"]
        )

        images, weights, _, _, _ = next(
            iter(loader)
        )

        x, batch, slots = normalize_gpu(
            images,
            device
        )

        assert slots == 4
        assert x.is_cuda

        set_seed(CFG["seed"])

        smoke_model = create_model(
            device
        )

        smoke_model.train()

        logits = smoke_model(x).reshape(
            batch,
            slots
        )

        loss = weighted_loss(
            logits,
            weights.to(device)
        )

        assert torch.isfinite(loss)

        loss.backward()

        torch.cuda.synchronize()

        report["smoke_test"] = {
            "status": "PASSED",
            "gpu_forward": True,
            "gpu_backward": True,
            "batch_pairs": batch,
            "batch_images": batch * slots,
            "input_shape": list(x.shape),
            "loss": float(loss.item()),
            "model_parameters": sum(
                p.numel()
                for p in smoke_model.parameters()
            )
        }

        del smoke_model, x, logits, loss
        del images, weights, loader

        torch.cuda.empty_cache()

        save_report()

        print("GPU SMOKE TEST PASSED", flush=True)

        # ----------------------------------------------------
        # Train both experimental controls
        # ----------------------------------------------------

        for name in CFG["models"]:

            run_model(
                name=name,
                augmented=(
                    name == "B04_EfficientNetB0_Augmented"
                ),
                records=records,
                signature=signature,
                device=device
            )

        report["scientific_constraints"] = {
            "matched_training_seed": True,
            "matched_backbone": True,
            "matched_pretrained_initialization": True,
            "matched_optimizer_configuration": True,
            "matched_maximum_training_epochs": True,
            "matched_validation_panel": True,
            "matched_model_selection_criterion": True,
            "source_group_partition_preserved": True,
            "duplicate_aware_authenticity_weights": True,
            "test_payloads_accessed": False,
            "external_payloads_accessed": False,
            "heldout_watermark_family_used": False,
            "test_threshold_tuning_performed": False,
            "multiple_seed_validation_completed": False,
            "proposed_model_trained": False
        }

        report["status"] = "STEP21_BACKBONE_COMPLETED"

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
            "STEP 07 EXECUTION SUMMARY"
        )

        print("Status:", report["status"])

        for name, info in report["models"].items():

            print("\n", name)

            print(
                json.dumps(
                    info,
                    indent=4,
                    default=str
                )
            )

        print(
            "\nElapsed minutes:",
            report["elapsed_minutes"]
        )

        print("Report:", OUTPUT, flush=True)


if __name__ == "__main__":

    import multiprocessing

    multiprocessing.freeze_support()

    main()
