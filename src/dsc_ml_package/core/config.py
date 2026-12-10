"""Layered configuration: package defaults -> preset -> spec -> runtime overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

PRESET_DIR = Path(__file__).resolve().parent.parent / "presets"


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``. Lists are replaced, not merged."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and "search" not in v:
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _yaml():
    from .deps import require

    return require("yaml", "YAML specs")


def read_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return _yaml().safe_load(fh) or {}


def dump_yaml(data: Any) -> str:
    return _yaml().safe_dump(data, sort_keys=False, default_flow_style=False)


def list_presets() -> list[str]:
    return sorted(p.stem for p in PRESET_DIR.glob("*.yaml") if not p.stem.startswith("_"))


def load_preset(name: str, extra_dirs: Iterable[str | Path] = ()) -> dict:
    """Load a preset by name (``balanced``, ``balanced@1``…). Plugins may add directories."""
    base_name = name.split("@")[0]
    for d in [*map(Path, extra_dirs), PRESET_DIR]:
        p = d / f"{base_name}.yaml"
        if p.exists():
            data = read_yaml(p)
            parent = data.pop("extends", None)
            if parent:
                data = deep_merge(load_preset(parent, extra_dirs), data)
            want = name.split("@")[1] if "@" in name else None
            have = str(data.get("preset_version", "1"))
            if want and want != have:
                raise ValueError(f"Preset '{base_name}' is version {have}, spec pins @{want}")
            return data
    raise KeyError(f"Unknown preset '{name}'. Available: {list_presets()}")


def parse_override(item: str) -> dict:
    """``optimize.n_trials=50`` -> ``{"optimize": {"n_trials": 50}}`` (value parsed as YAML)."""
    if "=" not in item:
        raise ValueError(f"Override must look like key.path=value, got {item!r}")
    key, raw = item.split("=", 1)
    value = _yaml().safe_load(raw)
    out: dict = {}
    cur = out
    parts = key.strip().split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value
    return out
