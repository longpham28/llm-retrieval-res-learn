"""JSON metadata helpers."""

from pathlib import Path
import json


def write_json(path, value, *, checkpoint=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.with_suffix(path.suffix + ".partial") if checkpoint else path
    try:
        target.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        if checkpoint:
            target.replace(path)
    finally:
        if checkpoint:
            target.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
