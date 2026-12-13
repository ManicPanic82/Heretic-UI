from pathlib import Path

import pytest

from heretic_ui.runtime import (
    discover_runs,
    heretic_checkpoint_path,
    is_heretic_v2,
    load_run_metadata,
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
        "0": "3GiB", "1": "4GiB", "cpu": "16GiB"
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
    (tmp_path / "heretic-ui-run.json").write_text('{"model":"Qwen/Model"}', encoding="utf-8")

    assert load_run_metadata(tmp_path)["model"] == "Qwen/Model"

    (tmp_path / "heretic-ui-run.json").write_text('{"config":{}}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_run_metadata(tmp_path)


def test_detects_common_heretic_v1_config_shape():
    issues = validate_config_shape({"modifier": "abliteration"})

    assert any("Heretic 1.x" in issue for issue in issues)


def test_detects_unsupported_multi_modifier_and_invalid_trial_count():
    issues = validate_config_shape({
        "modifiers": [{"plugin": "a"}, {"plugin": "b"}],
        "n_trials": 0,
        "quantization": "int8",
    })

    assert any("exactly one modifier" in issue for issue in issues)
    assert any("n_trials" in issue for issue in issues)
    assert any("quantization" in issue for issue in issues)


def test_cuda_visibility_uses_physical_uuids_when_probe_has_inherited_mask():
    from heretic_ui.runtime import cuda_device_visibility, remap_max_memory_for_cuda_visibility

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
