"""Layered configuration and TOML serialization."""

from copy import deepcopy
from pathlib import Path
import json
import tomllib


DEFAULT_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.toml"


def deep_merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {key}")
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path=None, overrides=(), *, seed=None, work_dir=None, device=None, smoke=None):
    if DEFAULT_PATH.exists():
        text = DEFAULT_PATH.read_text(encoding="utf-8")
    else:
        from importlib.resources import files
        text = files("llmrank.configs").joinpath("default.toml").read_text(encoding="utf-8")
    cfg = tomllib.loads(text)
    supplied = tomllib.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    cfg = deep_merge(cfg, supplied)
    for override in overrides:
        key, separator, value = override.partition("=")
        if not separator or not key or any(not p for p in key.split(".")):
            raise ValueError("Overrides require section.key=value")
        parsed = tomllib.loads("value = " + value)["value"]
        target, explicit = cfg, supplied
        parts = key.split(".")
        for part in parts[:-1]:
            if not isinstance(target.get(part), dict):
                raise ValueError(f"Unknown configuration section: {key}")
            target = target[part]
            explicit = explicit.setdefault(part, {})
        if parts[-1] not in target:
            raise ValueError(f"Unknown configuration key: {key}")
        target[parts[-1]] = explicit[parts[-1]] = parsed
    if seed is not None:
        for section, key in (("runtime", "seed"), ("data", "seed"),
                             ("embed", "seed"), ("metrics", "bootstrap_seed")):
            cfg[section][key] = seed
    for key, value in (("work_dir", work_dir), ("device", device), ("smoke", smoke)):
        if value is not None:
            cfg["runtime"][key] = value
    apply_smoke(cfg)
    cfg["efficiency"] = deep_merge(cfg["efficiency"], supplied.get("efficiency", {}))
    if cfg["efficiency"]["pools"] not in ("real", "synthetic"):
        raise ValueError('efficiency.pools must be "real" or "synthetic"')
    return cfg


def apply_smoke(cfg, *, benchmark=False):
    if cfg["runtime"]["smoke"]:
        cfg["stage2"]["max_epochs"] = min(cfg["stage2"]["max_epochs"], cfg["stage2"]["smoke"]["max_epochs"])
        if not benchmark:
            cfg["efficiency"].update(cfg["efficiency"]["smoke"])
        if benchmark:
            cfg["embed"]["backend"] = "hash"
    return cfg


def to_toml(cfg):
    lines = []

    def value_text(value):
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, str):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, list):
            return "[" + ", ".join(value_text(v) for v in value) + "]"
        if isinstance(value, (int, float)):
            return repr(value)
        raise ValueError(f"Unsupported TOML value: {value!r}")

    def emit(table, path):
        if path:
            lines.append("[" + ".".join(json.dumps(p) for p in path) + "]")
        for key, value in table.items():
            if not isinstance(value, dict):
                lines.append(f"{json.dumps(key)} = {value_text(value)}")
        lines.append("")
        for key, value in table.items():
            if isinstance(value, dict):
                emit(value, path + [key])

    emit(cfg, [])
    return "\n".join(lines).lstrip()


def save_config(cfg, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "effective_config.toml"
    path.write_text(to_toml(cfg), encoding="utf-8")


def check_resume_config(cfg, directory, sections):
    saved = tomllib.loads((Path(directory) / "effective_config.toml").read_text(encoding="utf-8"))
    if (any(saved.get(section) != cfg.get(section) for section in sections)
            or any(saved.get("runtime", {}).get(key) != cfg.get("runtime", {}).get(key)
                   for key in ("seed", "smoke"))):
        raise ValueError("Resume configuration changed")
