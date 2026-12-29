# ============================================================
# CAUSALMARK-NET
# STEP 09: VALIDATION-ONLY ARCHITECTURE OPTIMIZATION
# ============================================================

import sys
import json
import time
import hashlib
import subprocess
import traceback

from pathlib import Path
from datetime import datetime

ROOT = Path(r"E:\CausalMark_Net")
REPORTS = ROOT / "reports"
SCRIPTS = ROOT / "scripts"
CONFIGS = ROOT / "configs"

SOURCE = SCRIPTS / "step08_causalmark_training.py"
OUTPUT = REPORTS / "step09_optimization_report.json"

START = time.time()

report = {
    "project": "CausalMark-Net",
    "step": "09",
    "timestamp": datetime.now().isoformat(),
    "status": "RUNNING",
    "experiments": {},
    "errors": [],
    "warnings": []
}


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def save_report():

    report["elapsed_minutes"] = round(
        (time.time() - START) / 60, 3
    )

    temp = OUTPUT.with_suffix(".tmp")

    temp.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    temp.replace(OUTPUT)



def replace_once(*args, **kwargs):
    if len(args) != 3 or kwargs:
        raise RuntimeError(
            "Unexpected replacement function arguments."
        )

    source, old, new = args

    count = source.count(old)

    if count == 1:
        return source.replace(old, new, 1)

    # Accept equivalent numeric representations.
    numeric = (
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][+-]?\d+)?"
    )

    entry = (
        r"""^\s*["'](?P<key>\w+)["']\s*:\s*"""
        + r"(?P<value>" + numeric + r")"
        + r"\s*,?\s*$"
    )

    old_match = re.fullmatch(entry, old)
    new_match = re.fullmatch(entry, new)

    if old_match and new_match:

        key = old_match.group("key")
        new_key = new_match.group("key")

        if key == new_key:

            pattern = (
                r"""(["']"""
                + re.escape(key)
                + r"""["']\s*:\s*)"""
                + numeric
                + r"(?=\s*[,}])"
            )

            matches = list(re.finditer(pattern, source))

            if len(matches) == 1:

                value = new_match.group("value")

                updated = re.sub(
                    pattern,
                    lambda m: m.group(1) + value,
                    source,
                    count=1
                )

                ast.parse(updated)

                print(
                    f"[CONFIG REPAIR] {key} -> {value}"
                )

                return updated

    relevant = [
        line.strip()
        for line in source.splitlines()
        if "lambda_" in line
    ]

    raise RuntimeError(
        f"Cannot safely replace: {old!r}\n"
        f"Exact matches: {count}\n"
        "Available lambda configuration lines:\n"
        + "\n".join(relevant)
    )



EXPERIMENTS = {

    "V2A_ConservativeProjection": {
        "rank": 8,
        "gate_cap": 0.50,
        "lambda_watermark": 0.35,
        "lambda_counterfactual": 0.50,
        "lambda_interaction": 0.25,
        "lambda_separation": 0.10,
        "lambda_robust": 0.20
    },

    "V2B_BalancedObjective": {
        "rank": 16,
        "gate_cap": 1.00,
        "lambda_watermark": 0.15,
        "lambda_counterfactual": 0.15,
        "lambda_interaction": 0.10,
        "lambda_separation": 0.025,
        "lambda_robust": 0.10
    },

    "V2C_Combined": {
        "rank": 8,
        "gate_cap": 0.50,
        "lambda_watermark": 0.15,
        "lambda_counterfactual": 0.15,
        "lambda_interaction": 0.10,
        "lambda_separation": 0.025,
        "lambda_robust": 0.10
    }
}


try:

    previous = json.loads(
        (REPORTS / "step08_causalmark_report.json")
        .read_text(encoding="utf-8")
    )

    baselines = json.loads(
        (REPORTS / "step07_baseline_report.json")
        .read_text(encoding="utf-8")
    )

    assert previous["status"] == "STEP08_COMPLETED"
    assert baselines["status"] == "STEP07_COMPLETED"

    assert not previous["errors"]
    assert not baselines["errors"]

    assert sha256(SOURCE) == previous[
        "output_sha256"
    ]["training_script"]

    # Verify all original Step 08 artifacts.

    original_hashes = {}

    for key, filename in previous["outputs"].items():

        path = Path(filename)

        assert path.exists(), filename

        actual = sha256(path)

        assert actual == previous[
            "output_sha256"
        ][key], key

        original_hashes[key] = actual

    original_source = SOURCE.read_text(
        encoding="utf-8"
    )

    report["configuration"] = {
        "seed": 42,
        "maximum_epochs_per_experiment": 12,
        "experiments": EXPERIMENTS,
        "selection_metric": "val_auc_mean",
        "test_evaluation_permitted": False,
        "external_evaluation_permitted": False
    }

    # Freeze the experiment definitions before training.

    plan_path = CONFIGS / "step09_experiment_plan.json"

    plan = {
        "experiments": EXPERIMENTS,
        "original_step08_signature": previous[
            "protocol_signature"
        ],
        "original_source_sha256": sha256(SOURCE),
        "selection_metric": "val_auc_mean",
        "selection_candidates": [
            "CausalMark_Net_V1",
            *EXPERIMENTS.keys()
        ],
        "seed": 42
    }

    if plan_path.exists():

        assert json.loads(
            plan_path.read_text(encoding="utf-8")
        ) == plan, "Existing experiment plan differs."

    else:

        plan_path.write_text(
            json.dumps(plan, indent=4),
            encoding="utf-8"
        )

    save_report()

    # --------------------------------------------------------
    # Execute all three configurations sequentially.
    # --------------------------------------------------------

    for index, (name, cfg) in enumerate(
        EXPERIMENTS.items(),
        start=1
    ):

        print("\n" + "=" * 80)
        print(f"EXPERIMENT {index}/{len(EXPERIMENTS)}")
        print(name)
        print("=" * 80, flush=True)

        code = original_source

        # Isolate every experiment's outputs.

        code = replace_once(
            code,
            'RESULTS = ROOT / "results" / "step08"',
            f'RESULTS = ROOT / "results" / "step09" / "{name}"'
        )

        code = replace_once(
            code,
            'CHECKPOINTS = ROOT / "checkpoints" / "step08" / "CausalMark_Net"',
            f'CHECKPOINTS = ROOT / "checkpoints" / "step09" / "{name}"'
        )

        code = replace_once(
            code,
            '"step08_causalmark_report.json"',
            f'"step09_{name}_report.json"'
        )

        code = replace_once(
            code,
            '"step08_causalmark_protocol.json"',
            f'"step09_{name}_protocol.json"'
        )

        code = replace_once(
            code,
            '"step08_wise_calibration_panel.csv"',
            f'"step09_{name}_wise_panel.csv"'
        )

        # Apply predeclared hyperparameter changes.

        original_values = {
            "watermark_subspace_rank": 16,
            "lambda_watermark": 0.35,
            "lambda_counterfactual": 0.50,
            "lambda_interaction": 0.25,
            "lambda_separation": 0.10,
            "lambda_robust": 0.20
        }

        new_values = {
            "watermark_subspace_rank": cfg["rank"],
            "lambda_watermark": cfg["lambda_watermark"],
            "lambda_counterfactual": cfg["lambda_counterfactual"],
            "lambda_interaction": cfg["lambda_interaction"],
            "lambda_separation": cfg["lambda_separation"],
            "lambda_robust": cfg["lambda_robust"]
        }

        for key, value in new_values.items():

            old = f'"{key}": {original_values[key]},'
            new = f'"{key}": {value},'

            code = replace_once(
                code, old, new
            )

        # Bound adaptive projection strength.

        code = replace_once(
            code,
            "projected = z - (",
            f"gates = gates * {cfg['gate_cap']}\n\n"
            "        projected = z - ("
        )

        # Include gate cap in the signed configuration.

        code = replace_once(
            code,
            '"precision": "FP32"',
            f'"afsp_gate_cap": {cfg["gate_cap"]},\n'
            '    "precision": "FP32"'
        )

        code = replace_once(
            code,
            '"step": "08"',
            '"step": "09"'
        )

        code = replace_once(
            code,
            'report["status"] = "STEP08_COMPLETED"',
            'report["status"] = "STEP09_VARIANT_COMPLETED"'
        )

        # Save isolated executable script.

        script_path = (
            SCRIPTS / f"step09_{name}.py"
        )

        compile(
            code,
            str(script_path),
            "exec"
        )

        if script_path.exists():

            assert script_path.read_text(
                encoding="utf-8"
            ) == code, (
                f"Existing script differs: {name}"
            )

        else:

            script_path.write_text(
                code,
                encoding="utf-8"
            )

        variant_report_path = (
            REPORTS / f"step09_{name}_report.json"
        )

        # Skip verified completed experiments.

        completed = False

        if variant_report_path.exists():

            existing = json.loads(
                variant_report_path.read_text(
                    encoding="utf-8"
                )
            )

            if existing["status"] == (
                "STEP09_VARIANT_COMPLETED"
            ):

                assert not existing["errors"]

                for key, filename in existing[
                    "outputs"
                ].items():

                    assert sha256(Path(filename)) == (
                        existing["output_sha256"][key]
                    )

                completed = True

                print(
                    "Verified completed experiment. Skipping."
                )

        if not completed:

            process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(script_path)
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

                return_code = process.wait()

            except KeyboardInterrupt:

                process.terminate()
                process.wait()

                raise

            assert return_code == 0, (
                f"Process failed: {name}"
            )

        assert variant_report_path.exists()

        result = json.loads(
            variant_report_path.read_text(
                encoding="utf-8"
            )
        )

        assert result["status"] == (
            "STEP09_VARIANT_COMPLETED"
        ), result.get("errors")

        assert not result["errors"]

        assert result["data"]["training_pairs"] == (
            previous["data"]["training_pairs"]
        )

        assert result["data"]["validation_pairs"] == (
            previous["data"]["validation_pairs"]
        )

        assert not result["data"][
            "test_image_payloads_accessed"
        ]

        assert not result["data"][
            "external_image_payloads_accessed"
        ]

        for key, filename in result["outputs"].items():

            assert sha256(Path(filename)) == (
                result["output_sha256"][key]
            )

        report["experiments"][name] = {
            "status": "COMPLETED",
            "configuration": cfg,
            "best_epoch": result["best_epoch"],
            "epochs_completed": result["epochs_completed"],
            "validation_metrics": result[
                "best_validation_metrics"
            ],
            "checkpoint": result["outputs"][
                "best_checkpoint"
            ],
            "checkpoint_sha256": result[
                "output_sha256"
            ]["best_checkpoint"],
            "protocol_signature": result[
                "protocol_signature"
            ],
            "report": str(variant_report_path)
        }

        save_report()

    # --------------------------------------------------------
    # Comparative analysis and validation-only selection.
    # --------------------------------------------------------

    import pandas as pd

    rows = []

    for name, item in baselines["models"].items():

        rows.append({
            "model": name,
            "category": "BASELINE",
            **{
                k: v
                for k, v in item[
                    "best_validation_metrics"
                ].items()
                if not isinstance(v, dict)
            }
        })

    rows.append({
        "model": "CausalMark_Net_V1",
        "category": "PROPOSED",
        **{
            k: v
            for k, v in previous[
                "best_validation_metrics"
            ].items()
            if not isinstance(v, dict)
        }
    })

    for name, item in report["experiments"].items():

        rows.append({
            "model": name,
            "category": "PROPOSED",
            **{
                k: v
                for k, v in item[
                    "validation_metrics"
                ].items()
                if not isinstance(v, dict)
            }
        })

    comparison = pd.DataFrame(rows)

    comparison = comparison.sort_values(
        ["val_auc_mean", "model"],
        ascending=[False, True]
    ).reset_index(drop=True)

    reference = float(
        comparison.loc[
            comparison["model"] ==
            "B02_ResNet18_Augmented",
            "val_auc_mean"
        ].iloc[0]
    )

    comparison["delta_vs_augmented_auc"] = (
        comparison["val_auc_mean"] - reference
    )

    proposed = comparison[
        comparison["category"] == "PROPOSED"
    ]

    selected = proposed.iloc[0]

    selected_name = selected["model"]

    if selected_name == "CausalMark_Net_V1":

        selected_checkpoint = previous[
            "outputs"
        ]["best_checkpoint"]

        selected_hash = previous[
            "output_sha256"
        ]["best_checkpoint"]

    else:

        selected_checkpoint = report[
            "experiments"
        ][selected_name]["checkpoint"]

        selected_hash = report[
            "experiments"
        ][selected_name]["checkpoint_sha256"]

    assert sha256(
        Path(selected_checkpoint)
    ) == selected_hash

    # Verify Step 08 outputs remain unchanged.

    for key, filename in previous["outputs"].items():

        assert sha256(
            Path(filename)
        ) == original_hashes[key]

    result_dir = ROOT / "results" / "step09"

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison_path = (
        result_dir / "validation_model_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    report["selection"] = {
        "selected_proposed_model": selected_name,
        "checkpoint": selected_checkpoint,
        "checkpoint_sha256": selected_hash,
        "selection_metric": "val_auc_mean",
        "selected_mean_auc": float(
            selected["val_auc_mean"]
        ),
        "augmented_baseline_mean_auc": reference,
        "difference_vs_augmented_baseline": float(
            selected["val_auc_mean"] - reference
        ),
        "selected_proposed_exceeds_baseline": bool(
            selected["val_auc_mean"] > reference
        )
    }

    report["comparison_csv"] = str(comparison_path)

    report["comparison_sha256"] = sha256(
        comparison_path
    )

    report["scientific_constraints"] = {
        "original_step08_artifacts_preserved": True,
        "experiment_plan_frozen_before_training": True,
        "same_training_partition": True,
        "same_validation_partition": True,
        "same_validation_intervention_panel": True,
        "same_model_selection_metric": True,
        "test_payloads_accessed": False,
        "external_payloads_accessed": False,
        "heldout_watermark_family_used": False,
        "multiple_seeds_completed": False,
        "component_ablation_completed": False,
        "independent_test_superiority_established": False
    }

    report["status"] = "STEP09_COMPLETED"

    print("\n" + "=" * 80)
    print("VALIDATION COMPARISON")
    print("=" * 80)

    print(
        comparison[
            [
                "model",
                "val_auc_clean",
                "val_auc_marked",
                "val_auc_mean",
                "val_worst_watermark_method_auc",
                "delta_vs_augmented_auc"
            ]
        ].to_string(index=False)
    )

    print(
        "\nSelected proposed model:",
        selected_name
    )

except KeyboardInterrupt:

    report["status"] = "PAUSED_BY_USER"

    print(
        "\nPaused. Existing epoch checkpoints preserved."
    )

except Exception as exc:

    report["status"] = "STOPPED_WITH_ERROR"

    report["errors"].append(repr(exc))

    report["traceback"] = traceback.format_exc()

    print(report["traceback"])

finally:

    save_report()

    print("\n" + "=" * 80)
    print("STEP 09 EXECUTION SUMMARY")
    print("=" * 80)

    print("Status:", report["status"])

    print(
        "Completed experiments:",
        len(report["experiments"]),
        "/",
        len(EXPERIMENTS)
    )

    print(
        "Elapsed minutes:",
        report["elapsed_minutes"]
    )

    print("Report:", OUTPUT)