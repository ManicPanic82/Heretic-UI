"""Generate Optimised ARA variants of the bundled Heretic behavior profiles.

Each variant keeps the profile's scorers, prompts and model metadata, but:

- pins ``modifiers`` to the Optimised ARA plugin, and
- moves the ``[modifier.ARA]`` table (including nested prompt tables) to
  ``[modifier.OptimisedARA]``.

The plugin reference stays portable (``ara_optimized.py:OptimisedARA``);
Heretic UI resolves it to the local absolute path when the preset is loaded.

Run from the repository root:

    python scripts/generate_profile_variants.py
"""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import tomli_w

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRESETS = PROJECT_ROOT / "src" / "heretic_ui" / "presets"
PLUGIN_REFERENCE = "ara_optimized.py:OptimisedARA"
SUFFIX = ".optimised-ara"


def optimise_profile(data: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a profile with the ARA modifier replaced."""
    result = deepcopy(data)

    # Heretic 2.x applies exactly one modifier, so pin the list to it.
    result["modifiers"] = [{"plugin": PLUGIN_REFERENCE}]

    tables = result.get("modifier")
    if isinstance(tables, dict):
        ara = tables.pop("ARA", None)
        if isinstance(ara, dict):
            tables["OptimisedARA"] = ara
    return result


def main() -> int:
    count = 0
    for source in sorted(PRESETS.glob("config.*.toml")):
        if source.stem.endswith(SUFFIX):
            continue
        data = tomllib.loads(source.read_text(encoding="utf-8"))
        target = source.with_name(f"{source.stem}{SUFFIX}.toml")
        target.write_text(tomli_w.dumps(optimise_profile(data)), encoding="utf-8")
        print(f"wrote {target.name}")
        count += 1
    print(f"{count} Optimised ARA profile variant(s) generated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
