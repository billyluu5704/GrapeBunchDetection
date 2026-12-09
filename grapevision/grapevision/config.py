"""YAML config loading.

The package defaults (default_config.yaml) are loaded first, then a project
config is layered on top, then any in-code overrides.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

_PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = _PACKAGE_DIR / "default_config.yaml"
# In a source checkout, relative config paths resolve against the folder that
# holds pyproject.toml. An installed package has no such folder, so they
# resolve against the working directory instead.
PROJECT_ROOT = (
    _PACKAGE_DIR.parent
    if (_PACKAGE_DIR.parent / "pyproject.toml").is_file()
    else Path.cwd()
)


def _deep_merge(
    base: dict[str, Any], override: dict[str, Any]
) -> dict[str, Any]:
    """Returns a copy of `base` with `override` merged in, key by key."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(
    path: str | Path | None = None, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Loads the default config, then layers `path` and `overrides` on top.

    Args:
        path: Optional project config (YAML). Its keys replace the defaults;
            nested sections are merged key by key.
        overrides: Optional dict applied last, in the same way.

    Returns:
        The merged config.
    """
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if path is not None and Path(path).resolve() != DEFAULT_CONFIG:
        with open(path, encoding="utf-8") as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return cfg


def resolve_path(p: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolves a config path.

    Args:
        p: An absolute path, or a path relative to `root`.
        root: Folder that relative paths start from.

    Returns:
        The absolute path.
    """
    p = Path(p)
    return p if p.is_absolute() else (root / p).resolve()
