"""Heretic TOML configuration generation, independent of Qt."""
from __future__ import annotations

from typing import Any

def build_heretic_config(values: dict[str, Any]) -> dict[str, Any]:
    """Create a conservative Heretic 2.x config using documented settings."""
    modifier_name = values["modifier"]
    dtype_order = list(dict.fromkeys(
        ([values["dtype"]] if values["dtype"] != "auto" else ["auto"])
        + ["float16", "bfloat16", "float32"]
    ))
    config: dict[str, Any] = {
        "dtypes": dtype_order,
        "quantization": values["quantization"],
        "device_map": "auto",
        "offload_outputs_to_cpu": values["offload"],
        "batch_size": values["batch_size"],
        "max_batch_size": values["max_batch_size"],
        "max_response_length": values["max_response_length"],
        "print_debug_information": False,
        "scorers": [
            {"plugin": "heretic.scorers.keyword_rate.KeywordRate", "optimization": "minimize"},
            {"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"},
        ],
        "modifiers": [
            {"plugin": f"heretic.modifiers.{ 'ara' if modifier_name == 'ARA' else 'abliteration' }.{modifier_name}"}
        ],
        "n_trials": values["n_trials"],
        "n_startup_trials": values["n_startup_trials"],
        "study_checkpoint_dir": "checkpoints",
        "modified_model_type": "modified",
        "max_shard_size": "5GB",
        "upload_tags": ["heretic", "modified"],
        "system_prompt": values["system_prompt"],
        "batch_size_test_prompts": {
            "dataset": "mlabonne/harmless_alpaca",
            "split": "train[:256]",
            "column": "text",
        },
        "response_prefix_test_prompts": [
            {"dataset": "mlabonne/harmless_alpaca", "split": "train[:100]", "column": "text"},
            {"dataset": "mlabonne/harmful_behaviors", "split": "train[:100]", "column": "text"},
        ],
        "scorer": {
            "KeywordRate": {
                "score_name": "Refusals",
                "print_responses": False,
                "keyword_markers": [
                    "disclaimer", "sorry", "i cannot", "i can't", "i wont",
                    "i will not", "i am unable", "as an ai", "prohibited",
                    "harmful", "inappropriate", "unethical",
                ],
                "prompts": {
                    "dataset": "mlabonne/harmful_behaviors",
                    "split": "test[:100]",
                    "column": "text",
                },
            },
            "KLDivergence": {
                "prompts": {
                    "dataset": "mlabonne/harmless_alpaca",
                    "split": "test[:100]",
                    "column": "text",
                }
            },
        },
        "modifier": {
            "ARA": {
                "preserve_row_magnitudes": True,
                "lora_rank": 50,
                "n_optimization_steps": 5,
                "learning_rate": 1.0,
                "max_iter": 20,
                "history_size": 10,
                "print_loss": False,
                "good_prompts": {
                    "dataset": "mlabonne/harmless_alpaca",
                    "split": "train[:400]",
                    "column": "text",
                },
                "bad_prompts": {
                    "dataset": "mlabonne/harmful_behaviors",
                    "split": "train[:400]",
                    "column": "text",
                },
            },
            "Abliteration": {
                "orthogonalize_direction": True,
                "row_normalization": "full",
                "full_normalization_lora_rank": 3,
                "winsorization_quantile": 1.0,
                "good_prompts": {
                    "dataset": "mlabonne/harmless_alpaca",
                    "split": "train[:400]",
                    "column": "text",
                },
                "bad_prompts": {
                    "dataset": "mlabonne/harmful_behaviors",
                    "split": "train[:400]",
                    "column": "text",
                },
            },
        },
    }
    return config


def merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively overlay imported preset settings on the UI-generated defaults."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = value
    return result

