import os
import yaml
from typing import Any, Dict


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML config file.
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def merge_dict(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Shallow-merge dict b into a (b overrides)."""
    out = dict(a)
    out.update(b or {})
    return out


def resolve_paths(cfg: Dict[str, Any], dataset_dir: str) -> Dict[str, Any]:
    """Fill dataset-specific paths.
    Expected keys in cfg['paths'] (optional): checkpoints, reports, processed
    If user provides null/empty values, fall back to defaults under dataset_dir.
    """
    user_paths = (cfg.get('paths') or {})
    defaults = {
        'checkpoints': os.path.join(dataset_dir, 'checkpoints'),
        'reports': os.path.join(dataset_dir, 'reports'),
        'processed': os.path.join(dataset_dir, 'processed'),
    }
    paths: Dict[str, Any] = {}
    for key, def_val in defaults.items():
        val = user_paths.get(key)
        # Use user value only if it's a non-empty string; otherwise fallback to default
        if isinstance(val, str) and val.strip():
            paths[key] = val
        else:
            paths[key] = def_val
    cfg['paths'] = paths
    return cfg 