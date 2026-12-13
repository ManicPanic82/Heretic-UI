"""Tests for the bundled behavior profiles and their Optimised ARA variants."""

import tomllib
from pathlib import Path

from heretic_ui.configuration import (
    PORTABLE_ARA_PLUGIN,
    PROFILE_LABELS,
    available_presets,
    optimised_ara_plugin,
    presets_dir,
    resolve_plugin_references,
)

SUFFIX = ".optimised-ara"


def test_every_profile_has_a_labelled_optimised_ara_variant():
    folder = presets_dir()
    bases = [
        path
        for path in sorted(folder.glob("config.*.toml"))
        if not path.stem.endswith(SUFFIX)
    ]

    assert bases
    for base in bases:
        variant = base.with_name(f"{base.stem}{SUFFIX}.toml")
        assert variant.is_file(), variant.name
        assert variant.name in PROFILE_LABELS
        assert base.name in PROFILE_LABELS


def test_variants_pin_optimised_ara_and_drop_the_ara_table():
    folder = presets_dir()
    variants = sorted(folder.glob(f"config.*{SUFFIX}.toml"))

    assert variants
    for variant in variants:
        data = tomllib.loads(variant.read_text(encoding="utf-8"))
        assert data["modifiers"] == [{"plugin": PORTABLE_ARA_PLUGIN}], variant.name
        assert "ARA" not in data.get("modifier", {}), variant.name


def test_available_presets_lists_each_variant():
    names = {Path(path).name for _label, path in available_presets()}
    variants = {path.name for path in presets_dir().glob(f"config.*{SUFFIX}.toml")}

    assert variants <= names


def test_every_bundled_preset_is_labelled_listed_and_loadable():
    folder = presets_dir()
    files = sorted(folder.glob("config.*.toml"))

    assert files
    assert {path.name for path in files} <= set(PROFILE_LABELS)
    listed = {Path(path).name for _label, path in available_presets()}
    assert listed == {path.name for path in files}
    for path in files:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and data, path.name


def test_portable_plugin_reference_resolves_to_the_absolute_path():
    resolved = resolve_plugin_references(
        {"modifiers": [{"plugin": PORTABLE_ARA_PLUGIN}]}
    )

    reference = resolved["modifiers"][0]["plugin"]
    assert reference == optimised_ara_plugin()
    plugin_file = Path(reference.rsplit(":", 1)[0])
    assert plugin_file.is_file()
    assert plugin_file.name == "ara_optimized.py"
