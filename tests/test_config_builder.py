from pathlib import Path

from heretic_ui.configuration import (
    apply_ui_controls,
    build_heretic_config,
    merge_config,
    normalize_dataset_names,
    validate_config_shape,
)


def base_values():
    return {
        "dtype": "auto",
        "quantization": "none",
        "modifier": "ARA",
        "n_trials": 40,
        "n_startup_trials": 10,
        "batch_size": 0,
        "max_batch_size": 64,
        "max_response_length": 128,
        "offload": True,
        "system_prompt": "Be helpful.",
        "fast_eval": False,
    }


def test_default_config_uses_supported_heretic_2x_plugins():
    config = build_heretic_config(base_values())

    assert config["n_trials"] == 40
    assert config["n_startup_trials"] == 10
    assert config["quantization"] == "none"
    assert config["batch_size"] == 0
    assert config["scorers"][0]["plugin"] == "heretic.scorers.keyword_rate.KeywordRate"
    assert (
        config["scorers"][1]["plugin"] == "heretic.scorers.kl_divergence.KLDivergence"
    )
    assert config["modifiers"][0]["plugin"] == "heretic.modifiers.ara.ARA"
    assert config["modifier"]["ARA"]["preserve_row_magnitudes"] is True


def test_fast_eval_uses_smaller_prompt_splits():
    values = base_values()
    values["fast_eval"] = True
    config = build_heretic_config(values)
    assert config["batch_size_test_prompts"]["split"] == "train[:64]"
    assert all(
        item["split"] == "train[:30]" for item in config["response_prefix_test_prompts"]
    )
    assert config["scorer"]["KeywordRate"]["prompts"]["split"] == "test[:30]"
    assert config["scorer"]["KLDivergence"]["prompts"]["split"] == "test[:30]"


def test_fast_eval_ui_control_preserves_imported_preset_customizations():
    values = base_values()
    values["fast_eval"] = True
    preset = build_heretic_config(base_values())
    preset["scorer"]["KeywordRate"]["score_name"] = "Custom score"
    preset["scorer"]["KeywordRate"]["prompts"]["dataset"] = "custom/dataset"
    preset["response_prefix_test_prompts"][0]["column"] = "prompt"
    result = apply_ui_controls(preset, values)
    assert result["scorer"]["KeywordRate"]["score_name"] == "Custom score"
    assert result["scorer"]["KeywordRate"]["prompts"]["dataset"] == "custom/dataset"
    assert result["scorer"]["KeywordRate"]["prompts"]["split"] == "test[:30]"
    assert result["response_prefix_test_prompts"][0]["column"] == "prompt"
    assert result["response_prefix_test_prompts"][0]["split"] == "train[:30]"


def test_abliteration_modifier_selects_abliteration_plugin():
    values = base_values()
    values["modifier"] = "Abliteration"

    config = build_heretic_config(values)

    assert (
        config["modifiers"][0]["plugin"]
        == "heretic.modifiers.abliteration.Abliteration"
    )
    assert config["modifier"]["Abliteration"]["row_normalization"] == "full"


def test_optimised_ara_modifier_selects_external_plugin():
    values = base_values()
    values["modifier"] = "OptimisedARA"

    config = build_heretic_config(values)

    plugin = config["modifiers"][0]["plugin"]
    assert plugin.endswith("ara_optimized.py:OptimisedARA")
    # Prefer an absolute path when the plugin file is present in the checkout.
    assert Path(plugin.rsplit(":", 1)[0]).is_absolute()
    assert config["modifier"]["OptimisedARA"]["knn_mode"] == "optimised"
    assert config["modifier"]["OptimisedARA"]["preserve_row_magnitudes"] is True
    # The built-in ARA configuration stays available as an alternative.
    assert config["modifier"]["ARA"]["preserve_row_magnitudes"] is True


def test_imported_preset_overrides_nested_defaults_and_replaces_lists():
    base = {
        "n_trials": 100,
        "scorers": [{"plugin": "default", "optimization": "minimize"}],
        "scorer": {
            "KeywordRate": {
                "score_name": "Refusals",
                "prompts": {"split": "test[:100]"},
            }
        },
    }
    override = {
        "n_trials": 25,
        "scorers": [{"plugin": "custom", "optimization": "maximize"}],
        "scorer": {"KeywordRate": {"score_name": "Slop"}},
    }

    merged = merge_config(base, override)

    assert merged["n_trials"] == 25
    assert merged["scorers"] == [{"plugin": "custom", "optimization": "maximize"}]
    assert merged["scorer"]["KeywordRate"]["score_name"] == "Slop"
    assert merged["scorer"]["KeywordRate"]["prompts"]["split"] == "test[:100]"


def test_max_memory_is_emitted_only_when_provided():
    config = build_heretic_config(base_values())
    assert "max_memory" not in config

    values = base_values()
    values["max_memory"] = {"0": "5GiB", "cpu": "16GiB"}
    config = build_heretic_config(values)
    assert config["max_memory"] == {"0": "5GiB", "cpu": "16GiB"}


def test_validate_config_shape_checks_max_memory():
    assert validate_config_shape({"max_memory": {"0": "5GiB", "cpu": "16GiB"}}) == []
    assert validate_config_shape({"max_memory": {"0": 5}}) != []
    assert validate_config_shape({"max_memory": "5GiB"}) != []


def test_normalize_dataset_names_rewrites_legacy_ids_without_mutating():
    original = {
        "scorer": {
            "KeywordRate": {"prompts": {"dataset": "mlabonne/harmless_behaviors"}}
        },
        "modifier": {"ARA": {"bad_prompts": {"dataset": "mlabonne/harmful_behaviors"}}},
        "response_prefix_test_prompts": [{"dataset": "mlabonne/harmless_alpaca"}],
    }
    result = normalize_dataset_names(original)

    assert (
        result["scorer"]["KeywordRate"]["prompts"]["dataset"]
        == "heretic-org/harmful_behaviors"
    )
    assert (
        result["modifier"]["ARA"]["bad_prompts"]["dataset"]
        == "heretic-org/harmful_behaviors"
    )
    assert (
        result["response_prefix_test_prompts"][0]["dataset"]
        == "heretic-org/harmless_alpaca"
    )
    assert (
        original["scorer"]["KeywordRate"]["prompts"]["dataset"]
        == "mlabonne/harmless_behaviors"
    )


def test_apply_ui_controls_overrides_basic_values_but_keeps_advanced():
    values = base_values()
    values["n_trials"] = 3
    preset = {
        "n_trials": 10,
        "scorer": {"KeywordRate": {"score_name": "Custom"}},
    }
    merged = merge_config(build_heretic_config(values), preset)
    result = apply_ui_controls(merged, values)

    assert result["n_trials"] == 3
    assert result["scorer"]["KeywordRate"]["score_name"] == "Custom"
