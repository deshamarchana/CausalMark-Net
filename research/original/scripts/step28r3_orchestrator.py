# ============================================================
# STEP 28: CAUSALMARK-NET V4 MULTI-SEED REPLICATION
# ============================================================

from pathlib import Path
from datetime import datetime

import ast
import copy
import gc
import hashlib
import json
import pprint
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

ROOT = Path(r"E:\CausalMark_Net")

REPORTS = ROOT / "reports"
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results" / "step28r"

RESULTS.mkdir(parents=True, exist_ok=True)

OUTPUT = REPORTS / "step28_v4_multiseed_report.json"

PLAN = RESULTS / "step28_frozen_multiseed_plan.json"

SEEDS = [42, 123, 2026]

START = time.time()

report = {
    "project": "CausalMark-Net",
    "step": 28,
    "timestamp": datetime.now().isoformat(),
    "status": "RUNNING",
    "seeds": SEEDS,
    "experiments": {},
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


def save_report():

    report["elapsed_minutes"] = round(
        (time.time() - START) / 60,
        3
    )

    save_json(OUTPUT, report)


def find_cfg(source):

    tree = ast.parse(source)

    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "CFG"
            for target in node.targets
        )
    ]

    assert len(matches) == 1

    return matches[0]


def replace_cfg(source, configuration):

    node = find_cfg(source)

    lines = source.splitlines(
        keepends=True
    )

    lines[
        node.lineno - 1:node.end_lineno
    ] = [
        "CFG = "
        + pprint.pformat(
            configuration,
            sort_dicts=False
        )
        + "\n"
    ]

    return "".join(lines)


def redirect_step(value, seed):

    return str(value).replace(
        "step27",
        f"step28r_seed{seed}"
    )


# ------------------------------------------------------------
# 3. Joint identification metrics
# ------------------------------------------------------------

def joint_validation_metrics(path):

    df = pd.read_csv(
        path,
        dtype={"pair_id": str}
    )

    assert len(df) == 1768

    assert df["pair_id"].is_unique

    authenticity = df[[
        "real_clean_score",
        "fake_clean_score",
        "real_marked_score",
        "fake_marked_score"
    ]].to_numpy(dtype=float).reshape(-1)

    watermark = df[[
        "real_clean_wm_score",
        "fake_clean_wm_score",
        "real_marked_wm_score",
        "fake_marked_wm_score"
    ]].to_numpy(dtype=float).reshape(-1)

    weights = df[[
        "real_weight",
        "fake_weight",
        "real_weight",
        "fake_weight"
    ]].to_numpy(dtype=float).reshape(-1)

    for scores in [
        authenticity,
        watermark
    ]:

        assert np.isfinite(scores).all()

        assert (
            (scores >= 0)
            &
            (scores <= 1)
        ).all()

    assert (weights > 0).all()

    auth_labels = np.tile(
        [0, 1, 0, 1],
        len(df)
    )

    wm_labels = np.tile(
        [0, 0, 1, 1],
        len(df)
    )

    predicted_auth = (
        authenticity >= 0.5
    ).astype(int)

    predicted_wm = (
        watermark >= 0.5
    ).astype(int)

    true_state = (
        2 * wm_labels
        + auth_labels
    )

    predicted_state = (
        2 * predicted_wm
        + predicted_auth
    )

    target = (
        true_state == 3
    ).astype(int)

    predicted_target = (
        predicted_state == 3
    ).astype(int)

    return {
        "watermark_auc": float(
            roc_auc_score(
                wm_labels,
                watermark,
                sample_weight=weights
            )
        ),

        "watermark_balanced_accuracy": float(
            balanced_accuracy_score(
                wm_labels,
                predicted_wm,
                sample_weight=weights
            )
        ),

        "joint_accuracy": float(
            accuracy_score(
                true_state,
                predicted_state,
                sample_weight=weights
            )
        ),

        "joint_macro_f1": float(
            f1_score(
                true_state,
                predicted_state,
                labels=[0, 1, 2, 3],
                average="macro",
                sample_weight=weights,
                zero_division=0
            )
        ),

        "watermarked_deepfake_auc": float(
            roc_auc_score(
                target,
                authenticity * watermark,
                sample_weight=weights
            )
        ),

        "watermarked_deepfake_f1": float(
            f1_score(
                target,
                predicted_target,
                sample_weight=weights,
                zero_division=0
            )
        ),

        "watermarked_deepfake_precision": float(
            precision_score(
                target,
                predicted_target,
                sample_weight=weights,
                zero_division=0
            )
        ),

        "watermarked_deepfake_recall": float(
            recall_score(
                target,
                predicted_target,
                sample_weight=weights,
                zero_division=0
            )
        )
    }


# ------------------------------------------------------------
# 4. Main execution
# ------------------------------------------------------------

try:

    gc.collect()

    torch.cuda.empty_cache()

    assert ROOT.exists()

    assert torch.cuda.is_available()

    print("=" * 80)

    print("STEP 28: V4 MULTI-SEED REPLICATION")

    print("=" * 80)

    print("Python:", sys.executable)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Seeds:", SEEDS)

    # --------------------------------------------------------
    # 5. Verify previous experiments
    # --------------------------------------------------------

    s27_path = (
        REPORTS / "step27_v4_development_report.json"
    )

    s22_path = (
        REPORTS / "step22_multiseed_baselines_report.json"
    )

    s27 = load_json(s27_path)

    s22 = load_json(s22_path)

    assert s27["status"] == "STEP27_COMPLETED"

    assert s22["status"] == "STEP22_COMPLETED"

    assert not s27["errors"]

    assert not s22["errors"]

    assert len(s27["experiments"]) == 3

    protected = {
        str(s27_path): sha256(s27_path),

        str(s22_path): sha256(s22_path)
    }

    print("Step 27 and Step 22 reports: VERIFIED")

    # --------------------------------------------------------
    # 6. Create additional seed configurations
    # --------------------------------------------------------

    tasks = []

    rows = []

    for item in s27["plan"]["experiments"]:

        name = item["name"]

        original = s27["experiments"][name]

        assert original["status"] == "COMPLETED"

        source_path = Path(
            item["script"]
        )

        checkpoint_path = Path(
            original["checkpoint"]
        )

        predictions_path = Path(
            original["validation_predictions"]
        )

        assert sha256(source_path) == (
            item["script_sha256"]
        )

        assert sha256(checkpoint_path) == (
            original["checkpoint_sha256"]
        )

        assert sha256(predictions_path) == (
            original["validation_predictions_sha256"]
        )

        protected[str(source_path)] = sha256(
            source_path
        )

        protected[str(checkpoint_path)] = sha256(
            checkpoint_path
        )

        protected[str(predictions_path)] = sha256(
            predictions_path
        )

        original_report_path = Path(
            original["report"]
        )

        original_report = load_json(
            original_report_path
        )

        protected[str(original_report_path)] = sha256(
            original_report_path
        )

        child_expected_status = (
            original_report["status"]
        )

        original_source = source_path.read_text(
            encoding="utf-8-sig"
        )

        actual_cfg = ast.literal_eval(
            find_cfg(original_source).value
        )

        assert actual_cfg == item["configuration"]

        assert actual_cfg["seed"] == 42

        # Reuse verified development-seed results.

        row = copy.deepcopy(
            original["metrics"]
        )

        row["model"] = name

        row["seed"] = 42

        rows.append(row)

        report["experiments"][
            f"{name}_seed42"
        ] = {
            "status": "REUSED_VERIFIED",
            **original
        }

        for seed in [123, 2026]:

            new_cfg = copy.deepcopy(
                actual_cfg
            )

            new_cfg["seed"] = seed

            code = replace_cfg(
                original_source,
                new_cfg
            )

            code = redirect_step(
                code,
                seed
            )

            # Recover the previously verified calibration panel.

            s18_path = REPORTS / "step18_v3_development_report.json"
            s19_path = REPORTS / "step19_v3_multiseed_report.json"

            s18 = load_json(s18_path)
            s19 = load_json(s19_path)

            assert s18["status"] == "STEP18_COMPLETED"
            assert s19["status"] == "STEP19_COMPLETED"
            assert not s19["errors"]

            protected[str(s18_path)] = sha256(s18_path)
            protected[str(s19_path)] = sha256(s19_path)

            original_v3 = next(
                p for p in s18["plan"]["experiments"]
                if p["name"] == "V3_ForgeryPreserving"
            )

            seed_plan = next(
                p for p in s19["plan"]["experiments"]
                if p["model"] == "V3_ForgeryPreserving"
                and int(p["seed"]) == seed
            )

            seed_result = s19["experiments"][
                seed_plan["experiment_id"]
            ]

            assert seed_result["status"] == "COMPLETED"

            old_hash = original_v3[
                "calibration_panel_sha256"
            ]

            new_hash = seed_plan[
                "calibration_panel_sha256"
            ]

            seed_report_path = Path(seed_result["report"])

            seed_report = load_json(seed_report_path)

            calibration = seed_report["wise_calibration"]

            manifest_path = Path(calibration["manifest"])

            assert calibration["manifest_sha256"] == new_hash

            assert sha256(manifest_path) == new_hash

            protected[str(seed_report_path)] = sha256(seed_report_path)
            protected[str(manifest_path)] = new_hash

            assert code.count(old_hash) == 1

            code = code.replace(old_hash, new_hash, 1)

            print(
                f"Calibration verified: {name}, seed={seed}"
            )

            print("Calibration SHA256:", new_hash)

            new_script = Path(
                redirect_step(
                    source_path,
                    seed
                )
            )

            new_report = Path(
                redirect_step(
                    original_report_path,
                    seed
                )
            )

            new_checkpoint = Path(
                redirect_step(
                    checkpoint_path,
                    seed
                )
            )

            new_predictions = Path(
                redirect_step(
                    predictions_path,
                    seed
                )
            )

            assert new_script != source_path

            assert new_report != original_report_path

            assert new_checkpoint != checkpoint_path

            assert new_predictions != predictions_path

            assert new_report.name in code

            assert ast.literal_eval(
                find_cfg(code).value
            ) == new_cfg

            compile(
                code,
                str(new_script),
                "exec"
            )

            if new_script.exists():

                assert new_script.read_text(
                    encoding="utf-8-sig"
                ) == code, (
                    f"Existing script differs: "
                    f"{new_script}"
                )

            else:

                new_script.write_text(
                    code,
                    encoding="utf-8"
                )

            tasks.append({
                "model": name,

                "seed": seed,

                "configuration": new_cfg,

                "script": str(new_script),

                "script_sha256": sha256(
                    new_script
                ),

                "report": str(new_report),

                "checkpoint": str(new_checkpoint),

                "predictions": str(new_predictions),

                "expected_status": child_expected_status
            })

    assert len(rows) == 3

    assert len(tasks) == 6

    # Interleave models by seed for balanced execution.

    tasks.sort(
        key=lambda x: (
            x["seed"],
            x["model"]
        )
    )

    # --------------------------------------------------------
    # 7. Freeze replication protocol
    # --------------------------------------------------------

    plan_data = {
        "seeds": SEEDS,

        "experiments": tasks,

        "reuse_verified_seed42": True,

        "same_backbone": True,

        "same_training_partition": True,

        "same_validation_panel": True,

        "same_maximum_epochs": 12,

        "same_hyperparameters_except_seed": True,

        "classification_threshold": 0.5,

        "checkpoint_selection_metric":
            "MEAN_CLEAN_MARKED_VALIDATION_AUC",

        "test_evaluation_permitted": False,

        "external_evaluation_permitted": False,

        "protected_artifacts": protected
    }

    if PLAN.exists():

        assert load_json(PLAN) == plan_data, (
            "Frozen replication plan differs."
        )

    else:

        save_json(
            PLAN,
            plan_data
        )

    report["plan"] = plan_data

    report["plan_sha256"] = sha256(PLAN)

    save_report()

    print("\nPreflight verification: PASSED")

    print("Previously completed runs:", len(rows))

    print("Additional training runs:", len(tasks))

    # --------------------------------------------------------
    # 8. Verify completed training runs
    # --------------------------------------------------------

    def verify_completed(task):

        child_path = Path(
            task["report"]
        )

        if not child_path.exists():

            return None

        child = load_json(
            child_path
        )

        if child.get("status") != (
            task["expected_status"]
        ):

            return None

        assert not child["errors"]

        assert child["configuration"] == (
            task["configuration"]
        )

        assert sha256(task["script"]) == (
            task["script_sha256"]
        )

        for key, filename in (
            child["outputs"].items()
        ):

            assert sha256(filename) == (
                child["output_sha256"][key]
            )

        checkpoint = Path(
            child["outputs"]["best_checkpoint"]
        )

        predictions = Path(
            child["outputs"]["validation_predictions"]
        )

        assert checkpoint == Path(
            task["checkpoint"]
        )

        assert predictions == Path(
            task["predictions"]
        )

        metrics = child[
            "best_validation_metrics"
        ]

        joint = joint_validation_metrics(
            predictions
        )

        row = {
            "model": task["model"],

            "seed": task["seed"],

            "best_epoch": child["best_epoch"],

            "val_auc_clean": metrics[
                "val_auc_clean"
            ],

            "val_auc_marked": metrics[
                "val_auc_marked"
            ],

            "val_auc_mean": metrics[
                "val_auc_mean"
            ],

            "val_worst_watermark_method_auc":
                metrics[
                    "val_worst_watermark_method_auc"
                ],

            **joint
        }

        return {
            "status": "COMPLETED",

            "configuration": task["configuration"],

            "seed": task["seed"],

            "script": task["script"],

            "script_sha256": task["script_sha256"],

            "report": str(child_path),

            "checkpoint": str(checkpoint),

            "checkpoint_sha256": sha256(
                checkpoint
            ),

            "validation_predictions": str(
                predictions
            ),

            "validation_predictions_sha256": sha256(
                predictions
            ),

            "metrics": row
        }

    # --------------------------------------------------------
    # 9. Execute six additional training runs
    # --------------------------------------------------------

    for index, task in enumerate(
        tasks,
        start=1
    ):

        name = (
            f"{task['model']}_seed{task['seed']}"
        )

        print("\n" + "=" * 80)

        print(
            f"EXPERIMENT {index}/6: {name}"
        )

        print("=" * 80)

        run_start = time.time()

        existing = verify_completed(task)

        if existing is not None:

            print(
                "Verified completed run recovered."
            )

            completed = existing

        else:

            log_path = (
                RESULTS / f"{name}.log"
            )

            report["experiments"][name] = {
                "status": "RUNNING",

                "script": task["script"],

                "log": str(log_path)
            }

            save_report()

            with open(
                log_path,
                "a",
                encoding="utf-8"
            ) as logfile:

                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        task["script"]
                    ],

                    cwd=str(ROOT),

                    stdout=subprocess.PIPE,

                    stderr=subprocess.STDOUT,

                    text=True,

                    encoding="utf-8",

                    errors="replace",

                    bufsize=1
                )

                try:

                    for line in process.stdout:

                        print(
                            line,
                            end="",
                            flush=True
                        )

                        logfile.write(line)

                        logfile.flush()

                    return_code = process.wait()

                except KeyboardInterrupt:

                    process.terminate()

                    process.wait()

                    raise

            assert return_code == 0, (
                f"Training failed: {name}"
            )

            completed = verify_completed(
                task
            )

            assert completed is not None, (
                f"Incomplete training outputs: "
                f"{name}"
            )

        completed["elapsed_minutes"] = round(
            (time.time() - run_start) / 60,
            3
        )

        rows.append(
            completed["metrics"]
        )

        report["experiments"][name] = completed

        save_report()

        print("\nEXPERIMENT COMPLETED")

        print(
            "Validation AUC:",
            round(
                completed["metrics"]["val_auc_mean"],
                6
            )
        )

        print(
            "Joint macro F1:",
            round(
                completed["metrics"]["joint_macro_f1"],
                6
            )
        )

        gc.collect()

        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 10. Consolidate three-seed experimental results
    # --------------------------------------------------------

    df = pd.DataFrame(rows)

    assert len(df) == 9

    assert not df.duplicated([
        "model",
        "seed"
    ]).any()

    for model, group in df.groupby("model"):

        assert set(group["seed"]) == set(SEEDS)

    # Match EfficientNet-B0 binary baseline by seed.

    b04 = pd.DataFrame(
        s22["individual_results"]
    )

    b04 = b04[
        b04["model"] == "B04_EfficientNetB0_Augmented"
    ][[
        "seed",
        "val_auc_mean"
    ]].rename(
        columns={
            "val_auc_mean": "B04_reference_auc"
        }
    )

    assert len(b04) == 3

    df = df.merge(
        b04,
        on="seed",
        how="left",
        validate="many_to_one"
    )

    assert df["B04_reference_auc"].notna().all()

    df["delta_vs_B04_auc_pp"] = (
        df["val_auc_mean"]
        - df["B04_reference_auc"]
    ) * 100

    df = df.sort_values([
        "model",
        "seed"
    ]).reset_index(drop=True)

    # --------------------------------------------------------
    # 11. Compute mean and standard deviation
    # --------------------------------------------------------

    metric_columns = [
        "val_auc_clean",
        "val_auc_marked",
        "val_auc_mean",
        "val_worst_watermark_method_auc",
        "watermark_auc",
        "watermark_balanced_accuracy",
        "joint_accuracy",
        "joint_macro_f1",
        "watermarked_deepfake_auc",
        "watermarked_deepfake_f1",
        "watermarked_deepfake_precision",
        "watermarked_deepfake_recall",
        "delta_vs_B04_auc_pp"
    ]

    summary = (
        df.groupby("model")[metric_columns]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    summary.columns = [
        "_".join(
            str(x)
            for x in column
            if x
        )
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]

    # --------------------------------------------------------
    # 12. Seed-matched methodology comparisons
    # --------------------------------------------------------

    proposed_name = (
        "V4_EfficientNet_ForgeryPreserving"
    )

    proposed = df[
        df["model"] == proposed_name
    ]

    comparisons = []

    for comparator in [
        "B06_EfficientNet_DualHead",
        "B07_EfficientNet_SpatialSpectral"
    ]:

        baseline = df[
            df["model"] == comparator
        ]

        matched = proposed.merge(
            baseline,

            on="seed",

            suffixes=(
                "_proposed",
                "_baseline"
            ),

            validate="one_to_one"
        )

        assert len(matched) == 3

        for metric in [
            "val_auc_mean",
            "val_auc_marked",
            "watermark_auc",
            "joint_macro_f1",
            "watermarked_deepfake_auc",
            "watermarked_deepfake_f1",
            "watermarked_deepfake_recall"
        ]:

            delta = (
                matched[
                    f"{metric}_proposed"
                ]

                - matched[
                    f"{metric}_baseline"
                ]
            )

            comparisons.append({
                "proposed": proposed_name,

                "comparator": comparator,

                "metric": metric,

                "matched_seeds": len(delta),

                "mean_difference_pp": float(
                    delta.mean() * 100
                ),

                "std_difference_pp": float(
                    delta.std() * 100
                ),

                "positive_seed_differences": int(
                    (delta > 0).sum()
                )
            })

    comparison_df = pd.DataFrame(
        comparisons
    )

    # --------------------------------------------------------
    # 13. Save reproducible outputs
    # --------------------------------------------------------

    outputs = {
        "individual_seed_results": df,

        "three_seed_summary": summary,

        "matched_seed_comparisons": comparison_df
    }

    for name, frame in outputs.items():

        path = (
            RESULTS / f"step28_{name}.csv"
        )

        frame.to_csv(
            path,
            index=False
        )

        report["outputs"][name] = {
            "path": str(path),

            "sha256": sha256(path),

            "rows": len(frame)
        }

    # Verify all previous results remain unchanged.

    for filename, expected_hash in protected.items():

        assert sha256(filename) == expected_hash

    report["individual_results"] = df.to_dict(
        orient="records"
    )

    report["summary"] = summary.to_dict(
        orient="records"
    )

    report["paired_comparisons"] = (
        comparison_df.to_dict(
            orient="records"
        )
    )

    report["scientific_constraints"] = {
        "nine_model_seed_runs_verified": True,

        "three_matched_seeds": True,

        "efficientnet_backbone_matched": True,

        "dual_head_comparison_completed": True,

        "architecture_matched_control_completed": True,

        "same_training_and_validation_protocol": True,

        "original_artifacts_preserved": True,

        "classification_threshold": 0.5,

        "test_payloads_accessed": False,

        "external_payloads_accessed": False,

        "independent_confirmatory_superiority": False
    }

    report["status"] = "STEP28_COMPLETED"

    print("\n" + "=" * 80)

    print("FINAL THREE-SEED V4 RESULTS")

    print("=" * 80)

    display(
        summary[[
            "model",
            "val_auc_mean_mean",
            "val_auc_mean_std",
            "watermark_auc_mean",
            "joint_macro_f1_mean",
            "joint_macro_f1_std",
            "watermarked_deepfake_f1_mean",
            "delta_vs_B04_auc_pp_mean"
        ]].round(6)
    )

    print("\nMATCHED-SEED METHODOLOGY COMPARISONS")

    display(
        comparison_df.round(6)
    )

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

    completed_runs = sum(
        item.get("status") in [
            "COMPLETED",
            "REUSED_VERIFIED"
        ]
        for item in report["experiments"].values()
    )

    print("\n" + "=" * 80)

    print("STEP 28 EXECUTION SUMMARY")

    print("=" * 80)

    print("Status:", report["status"])

    print(
        "Completed experiments:",
        completed_runs,
        "/ 9"
    )

    print(
        "Elapsed minutes:",
        report["elapsed_minutes"]
    )

    print("Report:", OUTPUT)