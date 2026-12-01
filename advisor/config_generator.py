
import ast
import json

import pandas as pd


def parse_list(value):

    if isinstance(value, (list, tuple)):
        return list(dict.fromkeys(value))

    if pd.isna(value):
        return []

    try:

        parsed = ast.literal_eval(str(value))

    except (ValueError, SyntaxError):

        parsed = json.loads(str(value))

    if not isinstance(parsed, (list, tuple)):
        raise ValueError("Expected list metadata.")

    return list(dict.fromkeys(parsed))


def parse_bool(value):

    if pd.isna(value):
        raise ValueError("Missing boolean metadata.")

    normalized = str(value).strip().lower()

    if normalized in ["true", "1", "1.0"]:
        return True

    if normalized in ["false", "0", "0.0"]:
        return False

    raise ValueError(f"Invalid boolean: {value}")


def generate_configuration(response, kb):

    if response["status"] != "success":
        raise ValueError("No feasible recommendation.")

    best = response["recommendation"]

    matches = kb.training[
        kb.training["configuration_id"]
        == best["configuration_id"]
    ]

    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one training configuration."
        )

    row = matches.iloc[0]

    method = row["method"]

    config = {
        "advisor_version": "2.0",

        "configuration_id":
            best["configuration_id"],

        "candidate_id":
            best["candidate_id"],

        "mode": response["mode"],

        "model": row["model"],

        "hf_repository": row["hf_repository"],

        "method": method,

        "task": "sequence_classification",

        "dataset": "SST-2",

        "num_labels": 2,

        "peft_config": {
            "task_type": "SEQ_CLS",
            "r": int(row["rank"]),
            "lora_alpha": int(row["alpha"]),
            "lora_dropout": float(row["dropout"]),
            "bias": str(row["bias"]),

            "target_modules":
                parse_list(row["target_modules"]),

            "modules_to_save":
                parse_list(row["modules_to_save"]),

            "use_dora":
                parse_bool(row["use_dora"])
        },

        "training_config": {
            "learning_rate":
                float(row["learning_rate"]),

            "num_train_epochs":
                int(row["epochs"]),

            "per_device_train_batch_size":
                int(row["physical_batch_size"]),

            "gradient_accumulation_steps":
                int(row["gradient_accumulation_steps"]),

            "effective_batch_size":
                int(row["effective_batch_size"]),

            "max_length":
                int(row["max_length"]),

            "training_samples":
                int(row["training_samples"]),

            "seed": 42
        },

        "training_quantization": (
            {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_compute_dtype": "float16"
            }
            if method == "QLoRA"
            else None
        ),

        "deployment_config": None,

        "adapter_artifact_path":
            str(row["artifact_path"]),

        "benchmark": {
            "gpu": response["benchmark_gpu"],
            "validation_f1": best["ranking_f1"],
            "validation_accuracy":
                best["ranking_accuracy"],

            "estimated_vram_gib":
                best["estimated_vram_gib"],

            "advisor_score":
                best["advisor_score"],

            "speed_metric":
                best["speed_metric"],

            "speed_metric_unit":
                best["speed_metric_unit"]
        },

        "target_hardware": {
            "gpu": response["target_gpu"],
            "available_vram_gib":
                response["available_vram_gib"]
        },

        "warnings": response["warnings"]
    }

    if response["mode"] == "deployment":

        deployment_matches = kb.deployment[
            (
                kb.deployment["configuration_id"]
                == best["configuration_id"]
            )
            &
            (
                kb.deployment["deployment_format"]
                == best["deployment_format"]
            )
        ]

        if len(deployment_matches) != 1:
            raise ValueError(
                "Deployment benchmark not uniquely identified."
            )

        deployment_row = deployment_matches.iloc[0]

        precision = best["deployment_format"]

        deployment_config = {
            "format": precision,
            "batch_size": int(deployment_row["batch_size"]),
            "max_length": int(deployment_row["max_length"]),
            "base_dtype": "float16"
        }

        if precision == "INT8":

            deployment_config["quantization"] = {
                "load_in_8bit": True
            }

        elif precision == "INT4":

            deployment_config["quantization"] = {
                "load_in_4bit": True,

                "bnb_4bit_quant_type":
                    str(deployment_row["quantization_type"]),

                "bnb_4bit_use_double_quant":
                    parse_bool(
                        deployment_row["double_quantization"]
                    ),

                "bnb_4bit_compute_dtype":
                    str(deployment_row["compute_dtype"])
            }

        else:

            deployment_config["quantization"] = None

        config["deployment_config"] = deployment_config

    return config
