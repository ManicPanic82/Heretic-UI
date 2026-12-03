from heretic_ui.configuration import build_heretic_config, merge_config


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
    }


def test_default_config_uses_supported_heretic_2x_plugins():
    config = build_heretic_config(base_values())

    assert config["n_trials"] == 40
    assert config["n_startup_trials"] == 10
    assert config["quantization"] == "none"
    assert config["batch_size"] == 0
    assert config["scorers"][0]["plugin"] == "heretic.scorers.keyword_rate.KeywordRate"
    assert config["scorers"][1]["plugin"] == "heretic.scorers.kl_divergence.KLDivergence"
    assert config["modifiers"][0]["plugin"] == "heretic.modifiers.ara.ARA"
    assert config["modifier"]["ARA"]["preserve_row_magnitudes"] is True


def test_abliteration_modifier_selects_abliteration_plugin():
    values = base_values()
    values["modifier"] = "Abliteration"

    config = build_heretic_config(values)

    assert config["modifiers"][0]["plugin"] == "heretic.modifiers.abliteration.Abliteration"
    assert config["modifier"]["Abliteration"]["row_normalization"] == "full"


def test_imported_preset_overrides_nested_defaults_and_replaces_lists():
    base = {
        "n_trials": 100,
        "scorers": [{"plugin": "default", "optimization": "minimize"}],
        "scorer": {"KeywordRate": {"score_name": "Refusals", "prompts": {"split": "test[:100]"}}},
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
