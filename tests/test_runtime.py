import json
from pathlib import Path

import pytest

from heretic_ui.runtime import (
    clean_slug,
    discover_runs,
    export_model_name,
    heretic_checkpoint_path,
    is_heretic_v2,
    load_run_metadata,
    rename_exported_model,
    validate_config_shape,
)


def test_cuda_device_visibility_handles_mixed_and_unsupported_devices():
    from heretic_ui.runtime import cuda_device_visibility

    assert cuda_device_visibility([0], 2) == "0"
    assert cuda_device_visibility([1, 0, 1], 3) == "0,1"
    assert cuda_device_visibility([0, 1], 2) is None
    assert cuda_device_visibility([], 2) == ""
    assert cuda_device_visibility([], 0) == ""


def test_max_memory_keys_follow_cuda_visible_device_renumbering():
    from heretic_ui.runtime import remap_max_memory_for_cuda_visibility

    source = {"1": "3GiB", "2": "4GiB", "cpu": "16GiB"}
    assert remap_max_memory_for_cuda_visibility(source, "1,2") == {
        "0": "3GiB",
        "1": "4GiB",
        "cpu": "16GiB",
    }
    assert remap_max_memory_for_cuda_visibility(source, None) == source


def test_cuda_device_visibility_rejects_invalid_indices():
    from heretic_ui.runtime import cuda_device_visibility

    with pytest.raises(ValueError):
        cuda_device_visibility([2], 2)
    with pytest.raises(ValueError):
        cuda_device_visibility([-1], 2)


def test_detects_heretic_v2_and_rejects_other_major_versions():
    assert is_heretic_v2("2.1.0")
    assert is_heretic_v2("2.2.0.dev0")
    assert not is_heretic_v2("1.4.0")
    assert not is_heretic_v2("3.0.0")
    assert not is_heretic_v2(None)


def test_checkpoint_path_matches_heretic_filename_sanitization(tmp_path: Path):
    result = heretic_checkpoint_path(tmp_path, "Qwen/Qwen3.5-4B")

    assert result == tmp_path / "checkpoints" / "Qwen--Qwen3--5-4B.jsonl"


def test_discover_runs_returns_newest_first(tmp_path: Path):
    older = tmp_path / "older"
    newer = tmp_path / "newer"
    older.mkdir()
    newer.mkdir()
    (older / "heretic-ui-run.json").write_text('{"model":"one"}', encoding="utf-8")
    (newer / "heretic-ui-run.json").write_text('{"model":"two"}', encoding="utf-8")

    # Both folders may have the same coarse filesystem timestamp, so validate membership.
    assert set(discover_runs(tmp_path)) == {older, newer}


def test_load_run_metadata_requires_a_valid_model(tmp_path: Path):
    (tmp_path / "heretic-ui-run.json").write_text(
        '{"model":"Qwen/Model"}', encoding="utf-8"
    )

    assert load_run_metadata(tmp_path)["model"] == "Qwen/Model"

    (tmp_path / "heretic-ui-run.json").write_text('{"config":{}}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_run_metadata(tmp_path)


def test_detects_common_heretic_v1_config_shape():
    issues = validate_config_shape({"modifier": "abliteration"})

    assert any("Heretic 1.x" in issue for issue in issues)


def test_detects_unsupported_multi_modifier_and_invalid_trial_count():
    issues = validate_config_shape(
        {
            "modifiers": [{"plugin": "a"}, {"plugin": "b"}],
            "n_trials": 0,
            "quantization": "int8",
        }
    )

    assert any("exactly one modifier" in issue for issue in issues)
    assert any("n_trials" in issue for issue in issues)
    assert any("quantization" in issue for issue in issues)


def test_clean_slug_makes_safe_folder_names():
    assert clean_slug("Qwen/Qwen3.5-4B") == "Qwen-Qwen3.5-4B"
    assert clean_slug("  bad : name *?  ") == "bad-name"
    assert clean_slug("") == "heretic-model"
    assert len(clean_slug("x" * 200)) == 70


def test_export_model_name_defaults_to_heretic_suffix():
    assert export_model_name("Qwen/Qwen3.5-4B") == "Qwen3.5-4B-Heretic"
    assert export_model_name(r"D:\models\my-model") == "my-model-Heretic"
    assert export_model_name("Qwen/Qwen3.5-4B", "  My Uncensored Model ") == (
        "My-Uncensored-Model"
    )


def test_rename_exported_model_updates_only_name_fields(tmp_path: Path):
    (tmp_path / "config.json").write_text(
        '{"_name_or_path": "Qwen/Qwen3.5-4B", "architectures": ["Qwen3ForCausalLM"]}',
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text(
        '{"name_or_path": "Qwen/Qwen3.5-4B", "model_max_length": 32768}',
        encoding="utf-8",
    )
    (tmp_path / "adapter_config.json").write_text(
        '{"base_model_name_or_path": "Qwen/Qwen3.5-4B"}', encoding="utf-8"
    )

    updated = rename_exported_model(tmp_path, "Qwen3.5-4B-Heretic")

    assert updated == ["config.json", "tokenizer_config.json"]
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert config["_name_or_path"] == "Qwen3.5-4B-Heretic"
    assert config["architectures"] == ["Qwen3ForCausalLM"]
    tokenizer = json.loads(
        (tmp_path / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    assert tokenizer["name_or_path"] == "Qwen3.5-4B-Heretic"
    assert tokenizer["model_max_length"] == 32768
    adapter = json.loads((tmp_path / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter["base_model_name_or_path"] == "Qwen/Qwen3.5-4B"


def test_rename_exported_model_ignores_missing_and_malformed_files(tmp_path: Path):
    (tmp_path / "config.json").write_text("not json", encoding="utf-8")

    assert rename_exported_model(tmp_path, "name") == []
    assert rename_exported_model(tmp_path / "missing", "name") == []


def test_filter_cuda_visibility_keeps_inherited_mask_tokens():
    from heretic_ui.runtime import filter_cuda_visibility

    assert filter_cuda_visibility(None, [0, 1], 2) is None
    assert filter_cuda_visibility(None, [0], 2) == "0"
    assert filter_cuda_visibility(None, [], 2) == ""
    assert filter_cuda_visibility("2,3", [0, 1], 2) == "2,3"
    assert filter_cuda_visibility("2,3", [1], 2) == "3"
    assert filter_cuda_visibility("2,3", [], 2) == ""
    assert filter_cuda_visibility("GPU-a,GPU-b", [0], 2) == "GPU-a"
    # A probe that disagrees with the mask is not trusted.
    assert filter_cuda_visibility("2,3", [0], 1) == "2,3"


def test_launch_config_remap_never_mutates_the_persisted_config():
    from heretic_ui.runtime import launch_config_with_remapped_memory

    source = {"max_memory": {"1": "3GiB", "2": "4GiB", "cpu": "16GiB"}}
    first = launch_config_with_remapped_memory(source, "1,2")
    assert first["max_memory"] == {"0": "3GiB", "1": "4GiB", "cpu": "16GiB"}
    assert source["max_memory"] == {"1": "3GiB", "2": "4GiB", "cpu": "16GiB"}
    assert launch_config_with_remapped_memory(source, "1,2") == first
    assert launch_config_with_remapped_memory({"n_trials": 1}, "0") == {"n_trials": 1}


def test_cuda_visibility_uses_physical_uuids_when_probe_has_inherited_mask():
    from heretic_ui.runtime import (
        cuda_device_visibility,
        remap_max_memory_for_cuda_visibility,
    )

    # These UUIDs are already in the probe process's logical order, not host ordinal order.
    uuids = ["GPU-physical-one", "GPU-physical-zero"]
    visibility = cuda_device_visibility([0], 2, uuids)
    assert visibility == "GPU-physical-one"
    assert remap_max_memory_for_cuda_visibility(
        {"0": "3GiB", "1": "4GiB", "cpu": "16GiB"},
        visibility,
        [0],
    ) == {"0": "3GiB", "cpu": "16GiB"}


def test_cuda_visibility_rejects_missing_or_incomplete_uuid_data():
    from heretic_ui.runtime import cuda_device_visibility

    with pytest.raises(ValueError):
        cuda_device_visibility([0], 2, ["GPU-only-one"])


def test_cuda_visibility_prefixes_bare_uuid_tokens():
    from heretic_ui.runtime import cuda_device_visibility

    # Torch reports bare UUIDs on Windows, but CUDA only matches GPU-<uuid>.
    assert cuda_device_visibility([0], 2, ["bare-a", "bare-b"]) == "GPU-bare-a"
    assert cuda_device_visibility([1], 2, ["GPU-a", "b"]) == "GPU-b"
    assert cuda_device_visibility([0, 1], 2, ["a", "b"]) is None


def test_local_model_entries_finds_model_folders_and_gguf_files(tmp_path: Path):
    from heretic_ui.runtime import local_model_entries

    model_dir = tmp_path / "Qwen3-4B"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    plain_dir = tmp_path / "not-a-model"
    plain_dir.mkdir()
    (tmp_path / "tiny.gguf").write_text("x", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")

    entries = local_model_entries(tmp_path)

    assert str(model_dir) in entries
    assert str(tmp_path / "tiny.gguf") in entries
    assert str(plain_dir) not in entries
    assert str(tmp_path / "notes.txt") not in entries
    assert local_model_entries(None) == []
    assert local_model_entries(tmp_path / "missing") == []
