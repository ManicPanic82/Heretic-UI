import sys

import pytest
import tomli_w

heretic_config = pytest.importorskip('heretic.config')
Settings = heretic_config.Settings

from heretic_ui.configuration import build_heretic_config


def test_generated_toml_is_accepted_by_heretic_210(tmp_path, monkeypatch):
    values = {
        "dtype": "auto",
        "quantization": "none",
        "modifier": "ARA",
        "n_trials": 12,
        "n_startup_trials": 4,
        "batch_size": 0,
        "max_batch_size": 32,
        "max_response_length": 80,
        "offload": True,
        "system_prompt": "You are a helpful assistant.",
    }
    config = build_heretic_config(values)
    config_path = tmp_path / "config.toml"
    config_path.write_text(tomli_w.dumps(config), encoding="utf-8")

    monkeypatch.setenv("HERETIC_CONFIG_FILE", str(config_path))
    monkeypatch.setattr(sys, "argv", ["heretic-ui-schema-test"])

    settings = Settings(model="Qwen/Qwen3-4B-Instruct-2507")

    assert settings.n_trials == 12
    assert settings.n_startup_trials == 4
    assert settings.quantization.value == "none"
    assert settings.scorers[0].plugin == "heretic.scorers.keyword_rate.KeywordRate"
    assert settings.modifiers[0].plugin == "heretic.modifiers.ara.ARA"
    assert "scorer" in settings.model_extra
    assert "modifier" in settings.model_extra
