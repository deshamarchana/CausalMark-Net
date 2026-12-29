# ============================================================
# STEP 23: EXTENDED FROZEN MODEL EVALUATION
# CAUSALMARK-NET
# ============================================================

from pathlib import Path
from datetime import datetime
import json
import hashlib
import importlib
import traceback
import sys
import time
import gc

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm

from torchvision.models import efficientnet_b0
from sklearn.metrics import roc_auc_score

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

ROOT = Path(r"E:\CausalMark_Net")

REPORTS = ROOT / "reports"
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results" / "step23"
PREDICTIONS = RESULTS / "predictions"

RESULTS.mkdir(parents=True, exist_ok=True)
PREDICTIONS.mkdir(parents=True, exist_ok=True)

OUTPUT = REPORTS / "step23_extended_test_report.json"
PLAN = RESULTS / "step23_frozen_evaluation_plan.json"

BATCH_PAIRS = 4
EXPECTED_PAIRS = 1779
SEEDS = [42, 123, 2026]

START = time.time()

sys.path.insert(0, str(SCRIPTS))

report = {
    "project": "CausalMark-Net",
    "step": 23,
    "timestamp": datetime.now().isoformat(),
    "status": "RUNNING",
    "evaluation_type": "RETROSPECTIVE_SECONDARY",
    "training_permitted": False,
    "test_model_selection_permitted": False,
    "test_threshold_tuning_permitted": False,
    "completed_conditions": {},
    "errors": [],
    "outputs": {}
}

# ------------------------------------------------------------
# 2. Utility functions
# ------------------------------------------------------------

def load_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def save_json(path, data):

    path = Path(path)

    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8"
    )

    tmp.replace(path)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def atomic_csv(frame, path):

    path = Path(path)

    tmp = path.with_suffix(".tmp")

    frame.to_csv(tmp, index=False)

    tmp.replace(path)


def load_module(path):

    path = Path(path)

    module = importlib.import_module(path.stem)

    assert Path(module.__file__).resolve() == path.resolve()

    return module


def read_predictions(path):

    return pd.read_csv(
        path,
        dtype={
            "pair_id": str,
            "source_group": str,
            "quad_id": str,
            "seed_hex": str
        },
        keep_default_na=False
    )


def weighted_auc(frame, marked=True):

    suffix = "marked" if marked else "clean"

    n = len(frame)

    labels = np.concatenate([
        np.zeros(n),
        np.ones(n)
    ])

    scores = np.concatenate([
        frame[f"real_{suffix}_score"].astype(float),
        frame[f"fake_{suffix}_score"].astype(float)
    ])

    weights = np.concatenate([
        frame["real_weight"].astype(float),
        frame["fake_weight"].astype(float)
    ])

    return float(
        roc_auc_score(
            labels,
            scores,
            sample_weight=weights
        )
    )


def prediction_drift(frame):

    real = np.average(
        np.abs(
            frame["real_clean_score"]
            - frame["real_marked_score"]
        ),
        weights=frame["real_weight"]
    )

    fake = np.average(
        np.abs(
            frame["fake_clean_score"]
            - frame["fake_marked_score"]
        ),
        weights=frame["fake_weight"]
    )

    return float((real + fake) / 2)


def save_report():

    report["elapsed_minutes"] = round(
        (time.time() - START) / 60, 3
    )

    save_json(OUTPUT, report)


# ------------------------------------------------------------
# 3. Main execution
# ------------------------------------------------------------

try:

    assert ROOT.exists()
    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    torch.backends.cudnn.benchmark = False

    print("=" * 80)
    print("STEP 23: EXTENDED FROZEN TEST EVALUATION")
    print("=" * 80)

    print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # 4. Verify previous execution reports
    # --------------------------------------------------------

    files = {
        "s06": "step06_cwib_report.json",
        "s12": "step12_13_test_report.json",
        "s18": "step18_v3_development_report.json",
        "s19": "step19_v3_multiseed_report.json",
        "s21": "step21_stronger_baselines_report.json",
        "s22": "step22_multiseed_baselines_report.json"
    }

    expected_status = {
        "s06": "STEP06_COMPLETED",
        "s12": "STEP12_13_COMPLETED",
        "s18": "STEP18_COMPLETED",
        "s19": "STEP19_COMPLETED",
        "s21": "STEP21_COMPLETED",
        "s22": "STEP22_COMPLETED"
    }

    data = {}

    protected = {}

    for name, filename in files.items():

        path = REPORTS / filename

        data[name] = load_json(path)

        assert data[name]["status"] == expected_status[name]
        assert not data[name].get("errors")

        protected[str(path)] = sha256(path)

    s06 = data["s06"]
    s12 = data["s12"]
    s18 = data["s18"]
    s19 = data["s19"]
    s21 = data["s21"]
    s22 = data["s22"]

    assert s22["completed_runs"] == 6

    for key, filename in s06["outputs"].items():

        path = Path(filename)

        actual = sha256(path)

        assert actual == s06["output_sha256"][key]

        protected[str(path)] = actual

    print("Previous reports and dataset integrity: PASS")

    # --------------------------------------------------------
    # 5. Build frozen model specifications
    # --------------------------------------------------------

    specs = []

    def register(model, seed, item, script,
                 expected_script_hash=None):

        checkpoint = Path(item["checkpoint"])

        assert checkpoint.is_file()

        actual = sha256(checkpoint)

        assert actual == item["checkpoint_sha256"]

        script = Path(script)

        assert script.is_file()

        script_hash = sha256(script)

        if expected_script_hash is not None:

            assert script_hash == expected_script_hash

        protected[str(checkpoint)] = actual
        protected[str(script)] = script_hash

        specs.append({
            "model_id": f"{model}_seed{seed}",
            "family": model,
            "seed": int(seed),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": actual,
            "source_script": str(script),
            "source_sha256": script_hash
        })

    # B03 and V3: seed 42

    for plan_item in s18["plan"]["experiments"]:

        name = plan_item["name"]

        register(
            name,
            42,
            s18["experiments"][name],
            plan_item["script"],
            plan_item["script_sha256"]
        )

    # B03 and V3: additional seeds

    for plan_item in s19["plan"]["experiments"]:

        name = plan_item["model"]
        seed = int(plan_item["seed"])

        item = s19["experiments"][
            plan_item["experiment_id"]
        ]

        register(
            name,
            seed,
            item,
            plan_item["script"],
            plan_item["script_sha256"]
        )

    # EfficientNet-B0 and Xception: all three seeds

    baseline_plans = {
        item["model"]: item
        for item in s21["plan"]["experiments"]
    }

    for item in s22["individual_results"]:

        model = item["model"]
        seed = int(item["seed"])

        original_script = baseline_plans[model]["script"]

        if seed == 42:

            script = original_script

            expected_hash = baseline_plans[model][
                "script_sha256"
            ]

        else:

            script = original_script.replace(
                "step21",
                f"step22_seed{seed}"
            )

            expected_hash = None

        register(
            model,
            seed,
            item,
            script,
            expected_hash
        )

    assert len(specs) == 12

    assert len({
        item["model_id"] for item in specs
    }) == 12

    for family in {
        item["family"] for item in specs
    }:

        assert {
            item["seed"]
            for item in specs
            if item["family"] == family
        } == set(SEEDS)

    # --------------------------------------------------------
    # 6. Register six previously evaluated checkpoints
    # --------------------------------------------------------

    old_families = [
        "B02_ResNet18_Augmented",
        "CausalMark_V2B"
    ]

    old_models = {
        item["model_id"]: {
            "family": item["model_family"],
            "seed": int(item["seed"])
        }
        for item in s12["models"]
        if item["model_family"] in old_families
    }

    assert len(old_models) == 6

    conditions = []

    for tag, item in s12["completed_conditions"].items():

        assert item["status"] == "COMPLETE"

        path = Path(item["predictions"])

        assert sha256(path) == item["predictions_sha256"]

        protected[str(path)] = item["predictions_sha256"]

        conditions.append({
            "tag": tag,
            **item["condition"],
            "original_predictions": str(path)
        })

    assert len(conditions) == 27

    evaluation_plan = {
        "evaluation_type": "RETROSPECTIVE_SECONDARY",
        "models": specs,
        "reused_models": old_models,
        "conditions": conditions,
        "protected_artifacts": protected,
        "test_tuning": False,
        "training": False
    }

    if PLAN.exists():

        assert load_json(PLAN) == evaluation_plan, (
            "Existing evaluation plan differs."
        )

    else:

        save_json(PLAN, evaluation_plan)

    plan_hash = sha256(PLAN)

    report["plan_sha256"] = plan_hash
    report["new_models"] = specs
    report["reused_models"] = old_models

    save_report()

    print("Frozen additional checkpoints:", len(specs))
    print("Previously evaluated checkpoints:", len(old_models))

    # --------------------------------------------------------
    # 7. Load fixed test manifests
    # --------------------------------------------------------

    base = pd.read_csv(
        s06["outputs"]["base_pair_manifest"],
        dtype=str,
        keep_default_na=False
    )

    test = base[
        base["split"] == "test"
    ].copy()

    assert len(test) == EXPECTED_PAIRS
    assert test["pair_id"].is_unique

    assert test["source_group"].nunique() == 75

    for split in ["train", "val"]:

        assert not (
            set(test["source_group"])
            & set(
                base.loc[
                    base["split"] == split,
                    "source_group"
                ]
            )
        )

    for label in ["real", "fake"]:

        weight = test[
            f"{label}_auth_weight"
        ].astype(float)

        assert np.isfinite(weight).all()
        assert (weight > 0).all()

        test[f"{label}_weight"] = (
            weight * len(test) / weight.sum()
        )

    test = test.sort_values(
        "pair_id"
    ).reset_index(drop=True)

    quads = pd.read_csv(
        s06["outputs"]["quadruplet_manifest"],
        dtype=str,
        keep_default_na=False,
        usecols=[
            "quad_id",
            "pair_id",
            "split",
            "watermark_method",
            "watermark_strength",
            "watermark_regime",
            "seed_hex"
        ]
    )

    quads = quads[
        quads["split"] == "test"
    ].copy()

    quads["watermark_strength"] = (
        quads["watermark_strength"].astype(int)
    )

    assert len(quads) == EXPECTED_PAIRS * 27
    assert quads["quad_id"].is_unique

    print("Test pairs:", len(test))
    print("Test source groups:", test["source_group"].nunique())

    # --------------------------------------------------------
    # 8. Load frozen neural networks
    # --------------------------------------------------------

    wm = load_module(
        SCRIPTS / "cwib_watermarks_v1.py"
    )

    networks = {}
    metadata = dict(old_models)

    for spec in specs:

        name = spec["family"]
        model_id = spec["model_id"]

        checkpoint = torch.load(
            spec["checkpoint"],
            map_location="cpu",
            weights_only=False
        )

        # Support both proposed and baseline checkpoint formats.

        if "configuration" in checkpoint:

            cfg = checkpoint["configuration"]

        elif name.startswith(("B04", "B05")):

            # Recover configuration from frozen training protocol.
            protocol_path = Path(
                baseline_plans[name]["protocol"]
            )

            if spec["seed"] != 42:

                protocol_path = Path(
                    str(protocol_path).replace(
                        "step21",
                        f"step22_seed{spec['seed']}"
                    )
                )

            assert protocol_path.is_file(), (
                f"Missing protocol: {protocol_path}"
            )

            protocol = load_json(protocol_path)

            cfg = protocol["configuration"]

            assert checkpoint["signature"] == protocol["signature"], (
                "Checkpoint and protocol signatures do not match."
            )

            assert checkpoint["model_name"] == name

            assert name in cfg["models"]

            print(
                "Verified baseline protocol:",
                protocol_path.name
            )

        else:

            raise KeyError(
                f"Unsupported checkpoint format: {name}"
            )

        assert int(cfg["seed"]) == spec["seed"]

        state = checkpoint["model"]

        if name.startswith("B04"):

            network = efficientnet_b0(weights=None)

            if "classifier.1.weight" in state:

                network.classifier[1] = nn.Linear(
                    network.classifier[1].in_features,
                    1
                )

            elif "classifier.weight" in state:

                network.classifier = nn.Linear(
                    state["classifier.weight"].shape[1],
                    1
                )

            else:

                raise RuntimeError(
                    "Unknown EfficientNet classifier format."
                )

        elif name.startswith("B05"):

            network = timm.create_model(
                "legacy_xception.tf_in1k",
                pretrained=False,
                num_classes=1
            )

        else:

            module = load_module(
                spec["source_script"]
            )

            assert int(module.CFG["seed"]) == spec["seed"]

            network = module.CausalMarkNet(
                dimension=cfg["embedding_dimension"],
                rank=cfg["watermark_subspace_rank"],
                pretrained=False
            )

        network.load_state_dict(
            state,
            strict=True
        )

        network = network.to(device).eval()

        network.requires_grad_(False)

        networks[model_id] = network

        metadata[model_id] = {
            "family": name,
            "seed": spec["seed"]
        }

        print("Loaded:", model_id)

        del checkpoint, state

    # --------------------------------------------------------
    # 9. Inference function
    # --------------------------------------------------------

    @torch.inference_mode()
    def infer(network, images, family):

        n, slots, c, h, w = images.shape

        x = images.reshape(
            n * slots, c, h, w
        ).to(device).float().div_(255.0)

        if family.startswith("B05"):

            mean = [0.5, 0.5, 0.5]
            std = [0.5, 0.5, 0.5]

        else:

            mean = [0.485, 0.456, 0.406]
            std = [0.229, 0.224, 0.225]

        mean = torch.tensor(
            mean, device=device
        ).view(1, 3, 1, 1)

        std = torch.tensor(
            std, device=device
        ).view(1, 3, 1, 1)

        x = (x - mean) / std

        scores = torch.sigmoid(
            network(x).reshape(n, slots)
        ).cpu().numpy()

        assert np.isfinite(scores).all()

        return scores

    clean_cache = {}
    metrics = []

    expected_new_ids = set(networks)

    # --------------------------------------------------------
    # 10. Evaluate the 27 fixed conditions
    # --------------------------------------------------------

    for index, condition in enumerate(
        conditions, start=1
    ):

        tag = condition["tag"]
        method = condition["method"]
        strength = int(condition["strength"])
        regime = condition["regime"]

        condition_start = time.time()

        print("\n" + "=" * 80)
        print(f"CONDITION {index}/27")
        print(method, "| Strength:", strength, "|", regime)
        print("=" * 80)

        csv_path = PREDICTIONS / f"{tag}.csv"
        done_path = PREDICTIONS / f"{tag}_verified.json"

        selected = quads[
            (quads["watermark_method"] == method)
            &
            (quads["watermark_strength"] == strength)
        ].copy()

        assert set(selected["watermark_regime"]) == {regime}

        records = test.merge(
            selected.drop(columns=["split"]),
            on="pair_id",
            validate="one_to_one"
        ).sort_values("pair_id").reset_index(drop=True)

        assert len(records) == EXPECTED_PAIRS

        # Resume verified conditions.

        if done_path.exists():

            done = load_json(done_path)

            assert done["plan_sha256"] == plan_hash
            assert sha256(csv_path) == done["sha256"]

            frame = read_predictions(csv_path)

            print("Condition already completed. Reusing.")

        else:

            rows = []

            for start in range(
                0, len(records), BATCH_PAIRS
            ):

                batch = records.iloc[
                    start:start + BATCH_PAIRS
                ]

                image_list = []

                for row in batch.itertuples(index=False):

                    real = wm.load_rgb(row.real_path)
                    fake = wm.load_rgb(row.fake_path)

                    images = wm.make_quadruplet(
                        real,
                        fake,
                        method,
                        strength,
                        int(row.seed_hex, 16)
                    )

                    if index == 1:

                        selected_images = images

                    else:

                        selected_images = images[2:4]

                    image_list.append(
                        np.stack(selected_images)
                    )

                tensor = torch.from_numpy(
                    np.stack(image_list)
                ).permute(
                    0, 1, 4, 2, 3
                ).contiguous()

                batch_rows = list(
                    batch.itertuples(index=False)
                )

                for model_id, network in networks.items():

                    family = metadata[model_id]["family"]

                    scores = infer(
                        network, tensor, family
                    )

                    for j, row in enumerate(batch_rows):

                        key = (model_id, row.pair_id)

                        if index == 1:

                            rc, fc, rm, fm = map(
                                float, scores[j]
                            )

                            clean_cache[key] = (rc, fc)

                        else:

                            rc, fc = clean_cache[key]

                            rm, fm = map(
                                float, scores[j]
                            )

                        rows.append({
                            "model_id": model_id,
                            "pair_id": row.pair_id,
                            "source_group": row.source_group,
                            "manipulation_method": row.method,
                            "quad_id": row.quad_id,
                            "seed_hex": row.seed_hex,
                            "watermark_method": method,
                            "watermark_strength": strength,
                            "regime": regime,
                            "real_weight": float(row.real_weight),
                            "fake_weight": float(row.fake_weight),
                            "real_clean_score": rc,
                            "fake_clean_score": fc,
                            "real_marked_score": rm,
                            "fake_marked_score": fm
                        })

                processed = min(
                    start + BATCH_PAIRS,
                    len(records)
                )

                if processed % 200 == 0 or processed == len(records):

                    elapsed = time.time() - condition_start

                    speed = processed / max(elapsed, 0.001)

                    eta = (
                        (len(records) - processed)
                        / max(speed, 0.001)
                    )

                    print(
                        f"Pairs: {processed}/{len(records)}"
                        f" | ETA: {eta / 60:.1f} min",
                        flush=True
                    )

            frame = pd.DataFrame(rows)

        # ----------------------------------------------------
        # 11. Verify predictions
        # ----------------------------------------------------

        assert len(frame) == 12 * EXPECTED_PAIRS

        assert set(frame["model_id"]) == expected_new_ids

        assert not frame.duplicated(
            ["model_id", "pair_id"]
        ).any()

        for model_id, subset in frame.groupby("model_id"):

            assert set(subset["quad_id"]) == set(
                records["quad_id"]
            )

        score_columns = [
            "real_clean_score",
            "fake_clean_score",
            "real_marked_score",
            "fake_marked_score"
        ]

        for column in score_columns:

            values = frame[column].astype(float)

            assert np.isfinite(values).all()
            assert values.between(0, 1).all()

            frame[column] = values

        if not done_path.exists():

            atomic_csv(frame, csv_path)

            save_json(done_path, {
                "plan_sha256": plan_hash,
                "sha256": sha256(csv_path),
                "rows": len(frame)
            })

        # Restore clean predictions when resuming.

        if index == 1:

            for row in frame.itertuples(index=False):

                clean_cache[
                    (row.model_id, row.pair_id)
                ] = (
                    float(row.real_clean_score),
                    float(row.fake_clean_score)
                )

        # ----------------------------------------------------
        # 12. Reuse original B02 and V2B predictions
        # ----------------------------------------------------

        old = read_predictions(
            condition["original_predictions"]
        )

        old = old[
            old["model_id"].isin(old_models)
        ].copy()

        assert len(old) == 6 * EXPECTED_PAIRS

        assert not old.duplicated(
            ["model_id", "pair_id"]
        ).any()

        for model_id, subset in old.groupby("model_id"):

            assert set(subset["quad_id"]) == set(
                records["quad_id"]
            )

        combined = pd.concat(
            [frame, old],
            ignore_index=True
        )

        assert len(combined) == 18 * EXPECTED_PAIRS

        # ----------------------------------------------------
        # 13. Condition metrics
        # ----------------------------------------------------

        for model_id, subset in combined.groupby("model_id"):

            clean_auc = weighted_auc(
                subset, marked=False
            )

            marked_auc = weighted_auc(
                subset, marked=True
            )

            metrics.append({
                "model_id": model_id,
                "model": metadata[model_id]["family"],
                "seed": metadata[model_id]["seed"],
                "watermark_method": method,
                "watermark_strength": strength,
                "regime": regime,
                "clean_auc": clean_auc,
                "marked_auc": marked_auc,
                "clean_minus_marked_auc": (
                    clean_auc - marked_auc
                ),
                "prediction_drift": prediction_drift(subset)
            })

        report["completed_conditions"][tag] = {
            "status": "COMPLETED",
            "predictions": str(csv_path),
            "sha256": sha256(csv_path),
            "elapsed_minutes": round(
                (time.time() - condition_start) / 60, 3
            )
        }

        atomic_csv(
            pd.DataFrame(metrics),
            RESULTS / "step23_condition_metrics.csv"
        )

        save_report()

        print(f"Completed conditions: {index}/27")

        del frame, old, combined

        gc.collect()
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 14. Consolidate evaluation results
    # --------------------------------------------------------

    df = pd.DataFrame(metrics)

    assert len(df) == 18 * 27

    assert not df.duplicated([
        "model_id",
        "watermark_method",
        "watermark_strength"
    ]).any()

    regime_summary = (
        df.groupby(["model", "seed", "regime"])
        .agg(
            clean_auc=("clean_auc", "mean"),
            marked_auc=("marked_auc", "mean"),
            worst_auc=("marked_auc", "min"),
            prediction_drift=("prediction_drift", "mean")
        )
        .reset_index()
    )

    summary = (
        regime_summary.groupby(["model", "regime"])
        .agg(
            clean_auc_mean=("clean_auc", "mean"),
            clean_auc_std=("clean_auc", "std"),
            marked_auc_mean=("marked_auc", "mean"),
            marked_auc_std=("marked_auc", "std"),
            worst_auc_mean=("worst_auc", "mean"),
            prediction_drift_mean=("prediction_drift", "mean")
        )
        .reset_index()
    )

    summary = summary.sort_values([
        "regime", "marked_auc_mean"
    ], ascending=[True, False])

    # Seed-matched comparison against each baseline.

    comparisons = []

    proposed = regime_summary[
        regime_summary["model"] == "V3_ForgeryPreserving"
    ]

    for comparator in regime_summary["model"].unique():

        if comparator == "V3_ForgeryPreserving":
            continue

        baseline = regime_summary[
            regime_summary["model"] == comparator
        ]

        paired = proposed.merge(
            baseline,
            on=["seed", "regime"],
            suffixes=("_v3", "_baseline"),
            validate="one_to_one"
        )

        for regime, subset in paired.groupby("regime"):

            difference = (
                subset["marked_auc_v3"]
                - subset["marked_auc_baseline"]
            )

            comparisons.append({
                "comparator": comparator,
                "regime": regime,
                "matched_seeds": len(subset),
                "mean_auc_difference": float(difference.mean()),
                "auc_difference_percentage_points": float(
                    difference.mean() * 100
                ),
                "std_auc_difference": float(difference.std()),
                "positive_seed_differences": int(
                    (difference > 0).sum()
                )
            })

    comparisons = pd.DataFrame(comparisons)

    outputs = {
        "condition_metrics": (
            df,
            RESULTS / "step23_condition_metrics.csv"
        ),
        "regime_metrics": (
            regime_summary,
            RESULTS / "step23_regime_metrics.csv"
        ),
        "three_seed_summary": (
            summary,
            RESULTS / "step23_three_seed_summary.csv"
        ),
        "paired_comparisons": (
            comparisons,
            RESULTS / "step23_paired_comparisons.csv"
        )
    }

    for name, (frame, path) in outputs.items():

        atomic_csv(frame, path)

        report["outputs"][name] = {
            "path": str(path),
            "sha256": sha256(path),
            "rows": len(frame)
        }

    # Verify original artifacts remained unchanged.

    for filename, expected_hash in protected.items():

        assert sha256(filename) == expected_hash

    report["summary"] = summary.to_dict(orient="records")

    report["paired_comparisons"] = comparisons.to_dict(
        orient="records"
    )

    report["scientific_constraints"] = {
        "frozen_checkpoint_evaluation": True,
        "matched_test_conditions": True,
        "three_seed_comparison": True,
        "original_artifacts_unchanged": True,
        "previously_examined_test_set": True,
        "test_threshold_tuning": False,
        "test_model_selection": False,
        "independent_confirmatory_superiority": False
    }

    report["status"] = "STEP23_COMPLETED"

    print("\nFINAL THREE-SEED RESULTS")
    display(summary.round(6))

    print("\nV3 VS COMPARATORS")
    display(comparisons.round(6))

except KeyboardInterrupt:

    report["status"] = "PAUSED_BY_USER"

except Exception as e:

    report["status"] = "STOPPED_WITH_ERROR"

    report["errors"].append({
        "error": str(e),
        "traceback": traceback.format_exc()
    })

    traceback.print_exc()

finally:

    save_report()

    print("\n" + "=" * 80)
    print("STEP 23 EXECUTION SUMMARY")
    print("=" * 80)

    print("Status:", report["status"])

    print(
        "Completed conditions:",
        len(report["completed_conditions"]),
        "/ 27"
    )

    print("Elapsed minutes:", report["elapsed_minutes"])
    print("Report:", OUTPUT)