"""YAML-based configuration loader."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Loads and returns a YAML configuration file.

    Environment variables are supported via the ${VAR} syntax.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, encoding="utf-8") as f:
        content = f.read()

    # Simple environment-variable interpolation: ${VAR_NAME}
    import re
    def replace_env(match: re.Match) -> str:
        var = match.group(1)
        value = os.environ.get(var)
        if value is None:
            raise ValueError(f"Environment variable not found: {var}")
        return value

    content = re.sub(r"\$\{([^}]+)\}", replace_env, content)
    cfg = yaml.safe_load(content)
    return cfg


def get_nested(cfg: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Safely read a value from a nested dict."""
    for k in keys:
        if not isinstance(cfg, dict):
            return default
        cfg = cfg.get(k, default)
    return cfg
