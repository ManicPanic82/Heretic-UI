"""Small runtime helpers shared by the Heretic UI and its tests."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def is_heretic_v2(version: str | None) -> bool:
    """Return true only for a detected Heretic 2.x package version."""
    return bool(version and re.match(r"^2\.", version.strip()))


def heretic_checkpoint_path(run_dir: Path, model_id: str) -> Path:
    """Match Heretic's checkpoint filename normalization in main.py."""
    slug = "".join(
        char if (char.isalnum() or char in ("_", "-")) else "--"
        for char in model_id
    )
    return run_dir / "checkpoints" / f"{slug}.jsonl"


def load_run_metadata(run_dir: Path) -> dict[str, Any]:
    """Read the UI's run metadata, with a clear error for malformed files."""
    metadata_path = run_dir / "heretic-ui-run.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"No Heretic UI run metadata found in {run_dir}")
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("model"), str):
        raise ValueError(f"Invalid run metadata in {metadata_path}")
    return data


def discover_runs(workspace: Path) -> list[Path]:
    """Return run folders containing this UI's metadata, newest first."""
    if not workspace.is_dir():
        return []
    records = [
        folder for folder in workspace.iterdir()
        if folder.is_dir() and (folder / "heretic-ui-run.json").is_file()
    ]
    return sorted(records, key=lambda folder: folder.stat().st_mtime, reverse=True)


def validate_config_shape(config: Any) -> list[str]:
    """Return compatibility errors/warnings without pretending to validate plugins."""
    if not isinstance(config, dict):
        return ["The TOML document must contain a top-level settings table."]

    issues: list[str] = []
    if isinstance(config.get("modifier"), str):
        issues.append(
            "This looks like a Heretic 1.x configuration: 'modifier' is a string. "
            "Heretic 1.x configuration files are not compatible with Heretic 2.x."
        )
    if "modifiers" in config and not isinstance(config["modifiers"], list):
        issues.append("'modifiers' must be an array of plugin configuration tables.")
    if "scorers" in config and not isinstance(config["scorers"], list):
        issues.append("'scorers' must be an array of scorer configuration tables.")
    if isinstance(config.get("modifiers"), list) and len(config["modifiers"]) != 1:
        issues.append("Heretic 2.x currently supports exactly one modifier per run.")
    if config.get("quantization") not in (None, "none", "bnb_4bit"):
        issues.append("quantization must be 'none' or 'bnb_4bit'.")
    if "n_trials" in config and (
        not isinstance(config["n_trials"], int) or config["n_trials"] < 1
    ):
        issues.append("n_trials must be a positive integer.")
    return issues


def cuda_device_visibility(
    supported: list[int], total: int, device_uuids: list[str] | None = None
) -> str | None:
    """Build a CUDA visibility mask using physical UUIDs when available.

    The indices are logical indices in the probing process. UUIDs preserve
    physical identity even when that process inherited a CUDA visibility mask.
    None means all detected devices are supported; an empty string means none.
    """
    if not isinstance(total, int) or total < 0:
        raise ValueError("total must be a non-negative integer")
    if not isinstance(supported, list) or any(
        not isinstance(index, int) or index < 0 or index >= total
        for index in supported
    ):
        raise ValueError("supported device indices must be within the detected range")
    indices = sorted(set(supported))
    if device_uuids is not None:
        if len(device_uuids) != total or any(
            not isinstance(value, str) or not value.strip() for value in device_uuids
        ):
            raise ValueError("device UUIDs must identify every detected CUDA device")
        if total == 0 or not indices:
            return ""
        if len(indices) == total:
            return None
        return ",".join(device_uuids[index].strip() for index in indices)
    if total == 0 or not indices:
        return ""
    if len(indices) == total:
        return None
    return ",".join(str(index) for index in indices)


def remap_max_memory_for_cuda_visibility(
    max_memory: dict[str, str],
    visibility: str | None,
    visible_device_indices: list[int] | None = None,
) -> dict[str, str]:
    """Remap Accelerate GPU memory keys after CUDA_VISIBLE_DEVICES renumbers GPUs.

    When visibility contains UUIDs, visible_device_indices supplies the original
    logical indices in the exact order used to construct that UUID mask.
    """
    if visibility is None:
        return dict(max_memory)
    if visible_device_indices is not None:
        visible = list(visible_device_indices)
    else:
        try:
            visible = [int(index) for index in visibility.split(",") if index.strip()]
        except ValueError as exc:
            raise ValueError(
                "UUID visibility masks require visible_device_indices"
            ) from exc
    remapped: dict[str, str] = {}
    for key, value in max_memory.items():
        if str(key).isdigit():
            original_index = int(key)
            if original_index in visible:
                remapped[str(visible.index(original_index))] = value
        else:
            remapped[key] = value
    return remapped


def is_supported_torch(version: str | None) -> bool:
    """Heretic's documented minimum is PyTorch 2.6."""
    if not version:
        return False
    match = re.match(r"^(\d+)\.(\d+)", version.strip())
    if not match:
        return False
    return (int(match.group(1)), int(match.group(2))) >= (2, 6)
