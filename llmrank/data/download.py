"""Verified streaming acquisition of input files."""

import hashlib
from pathlib import Path
import shutil

import requests

from ..config import save_config
from ..io import write_json


CHUNK_BYTES = 1048576
TIMEOUT_SECONDS = 120
URL_TEMPLATE = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire(destination, *, url, expected_sha256, verify=True, from_path=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (not verify or sha256_file(destination) == expected_sha256):
        return "skipped"
    with destination.open("wb") as handle:
        if from_path is not None:
            with Path(from_path).open("rb") as source:
                shutil.copyfileobj(source, handle, length=CHUNK_BYTES)
        else:
            with requests.get(url, stream=True, timeout=TIMEOUT_SECONDS) as response:
                response.raise_for_status()
                for block in response.iter_content(chunk_size=CHUNK_BYTES):
                    if block:
                        handle.write(block)
    if verify and sha256_file(destination) != expected_sha256:
        destination.unlink()
        raise ValueError(f"SHA-256 mismatch: {destination.name}")
    return "written"


def download(cfg):
    directory = Path(cfg["runtime"]["work_dir"]) / "raw"
    save_config(cfg, directory)
    options = cfg["download"]
    records = {}
    for name, source in cfg["data"]["sources"].items():
        path = directory / source["filename"]
        url = source.get("url") or URL_TEMPLATE.format(id=source["drive_id"])
        status = acquire(path, url=url, expected_sha256=source["sha256"],
                         verify=options["verify"],
                         from_path=Path(options["from_dir"]) / source["filename"]
                         if options["from_dir"] else None)
        records[name] = {"filename": path.name, "sha256": sha256_file(path), "status": status}
    write_json(directory / "manifest.json", records)
    return records
