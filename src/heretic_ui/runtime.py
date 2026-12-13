"""Small runtime helpers shared by the Heretic UI and its tests."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def is_heretic_v2(version: str | None) -> bool:
    """Return true only for a detected Heretic 2.x package version."""
    return bool(version and re.match(r"^2\.", version.strip()))


def clean_slug(value: str) -> str:
    """Return a filesystem-safe name fragment for run and export folders."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-._")
    return (slug or "heretic-model")[:70]


def export_model_name(model: str, chosen: str = "") -> str:
    """Name an exported model: the user's choice, else ``<model>-Heretic``."""
    if chosen.strip():
        return clean_slug(chosen)
    # Accept Windows separators on every platform: a Linux/macOS install can
    # receive a Windows path pasted from another machine.
    label = Path(model.replace("\\", "/")).name or model
    return clean_slug(f"{label}-Heretic")


def rename_exported_model(folder: Path, name: str) -> list[str]:
    """Write the chosen name into an exported model's config files.

    Only cosmetic name fields are changed. Architecture, weights, tokenizer
    data and adapter base-model references are left untouched. Returns the
    names of the files that were updated.
    """
    updated: list[str] = []
    fields = {
        "config.json": "_name_or_path",
        "tokenizer_config.json": "name_or_path",
    }
    for filename, key in fields.items():
        path = folder / filename
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        data[key] = name
        try:
            path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except OSError:
            continue
        updated.append(filename)
    return updated


def heretic_checkpoint_path(run_dir: Path, model_id: str) -> Path:
    """Match Heretic's checkpoint filename normalization in main.py."""
    slug = "".join(
        char if (char.isalnum() or char in ("_", "-")) else "--" for char in model_id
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
        folder
        for folder in workspace.iterdir()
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


def cuda_uuid_token(value: str) -> str:
    """Return the canonical ``GPU-<uuid>`` form CUDA accepts in a mask.

    PyTorch reports bare UUIDs on some platforms (notably Windows), but
    CUDA_VISIBLE_DEVICES only matches the prefixed identifier; a bare UUID
    hides every device.
    """
    token = value.strip()
    return token if token.upper().startswith("GPU-") else f"GPU-{token}"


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
        not isinstance(index, int) or index < 0 or index >= total for index in supported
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
        return ",".join(cuda_uuid_token(device_uuids[index]) for index in indices)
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


def filter_cuda_visibility(
    inherited: str | None, supported: list[int], total: int
) -> str | None:
    """Combine a probe of visible GPUs with an inherited CUDA_VISIBLE_DEVICES.

    ``supported`` holds logical indices as seen through ``inherited``, so the
    inherited mask's own tokens are filtered rather than replaced. Returning
    None means leave the environment untouched; "" hides every GPU.
    """
    if inherited is None or not inherited.strip():
        return cuda_device_visibility(supported, total)
    tokens = [token.strip() for token in inherited.split(",") if token.strip()]
    if total != len(tokens):
        # Torch did not see exactly the mask's entries (invalid or MIG
        # entries), so keep the user's mask instead of risking a different
        # physical GPU being selected.
        return inherited
    supported_set = set(supported)
    kept = [token for index, token in enumerate(tokens) if index in supported_set]
    if not kept:
        return ""
    if len(kept) == len(tokens):
        return inherited
    return ",".join(kept)


def launch_config_with_remapped_memory(
    config: dict[str, Any],
    visibility: str | None,
    visible_device_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Return a launch copy of ``config`` with max_memory remapped.

    The input is never mutated: the persisted run configuration keeps the
    user's original device keys, so a resumed run is not remapped twice.
    """
    result = dict(config)
    max_memory = result.get("max_memory")
    if isinstance(max_memory, dict):
        result["max_memory"] = remap_max_memory_for_cuda_visibility(
            max_memory, visibility, visible_device_indices
        )
    return result


def local_model_entries(root: str | Path | None) -> list[str]:
    """Return model folders or GGUF files directly under ``root``.

    A directory counts as a model when it contains a ``config.json``; a
    ``.gguf`` file counts on its own. Missing or unreadable roots yield [].
    """
    if not root:
        return []
    base = Path(root)
    try:
        if not base.is_dir():
            return []
        children = sorted(base.iterdir(), key=lambda path: path.name.lower())
    except OSError:
        return []
    entries: list[str] = []
    for child in children:
        try:
            if child.is_dir() and (child / "config.json").is_file():
                entries.append(str(child))
            elif child.is_file() and child.suffix.lower() == ".gguf":
                entries.append(str(child))
        except OSError:
            continue
    return entries


def is_supported_torch(version: str | None) -> bool:
    """Heretic's documented minimum is PyTorch 2.6."""
    if not version:
        return False
    match = re.match(r"^(\d+)\.(\d+)", version.strip())
    if not match:
        return False
    return (int(match.group(1)), int(match.group(2))) >= (2, 6)
