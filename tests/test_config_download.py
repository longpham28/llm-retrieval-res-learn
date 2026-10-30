from pathlib import Path
from unittest.mock import MagicMock, patch
import hashlib
import tomllib

import pytest

from llmrank.cli import main
from llmrank.config import load_config, to_toml
from llmrank.data.download import acquire, download


def test_layering_and_toml_types(tmp_path):
    config = tmp_path / "override.toml"
    config.write_text('[runtime]\nseed=17\n[embed.bge]\nbatch_size=3\n')
    cfg = load_config(config, ["embed.bge.batch_size=7", "metrics.confidence=0.9",
                              "download.verify=false", 'runtime.device="cpu"',
                              "baselines.knn.k_values=[1, 3]"], seed=8)
    assert cfg["embed"]["bge"]["batch_size"] == 7
    assert cfg["embed"]["bge"]["max_seq_length"] == 512
    assert cfg["download"]["verify"] is False
    assert cfg["baselines"]["knn"]["k_values"] == [1, 3]
    assert cfg["metrics"]["confidence"] == 0.9
    assert cfg["metrics"]["bootstrap_seed"] == cfg["data"]["seed"] == cfg["embed"]["seed"] == 8
    assert cfg["runtime"]["seed"] == 8 and cfg["metrics"]["tie_seed"] == 2027
    assert tomllib.loads(to_toml(cfg)) == cfg


@pytest.mark.parametrize("override", ["missing=1", "data.missing=1"])
def test_invalid_override(override):
    with pytest.raises(ValueError):
        load_config(overrides=[override])


def test_stream_hash_skip_and_failure(tmp_path):
    body = b"content in streamed chunks"
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_content.return_value = [body[:5], b"", body[5:]]
    path = tmp_path / "input.txt"
    digest = hashlib.sha256(body).hexdigest()
    with patch("llmrank.data.download.requests.get", return_value=response) as get:
        assert acquire(path, url="https://example.invalid/file", expected_sha256=digest) == "written"
        assert path.read_bytes() == body
        assert acquire(path, url="unused", expected_sha256=digest) == "skipped"
        assert get.call_count == 1
        response.iter_content.return_value = [b"corrupt"]
        with pytest.raises(ValueError, match="SHA-256"):
            acquire(path, url="https://example.invalid/file", expected_sha256="wrong")
        assert not path.exists()


def test_copy_verify_and_skip(cfg):
    assert all(record["status"] == "written" for record in download(cfg).values())
    assert all(record["status"] == "skipped" for record in download(cfg).values())
    assert (Path(cfg["runtime"]["work_dir"]) / "raw" / "effective_config.toml").exists()


def test_common_flags_anywhere_and_show_config(tmp_path, capsys):
    path = tmp_path / "work"
    assert main(["--seed", "9", "show-config", "--work-dir", str(path),
                 "--set", "embed.chunk_size=12"]) == 0
    effective = tomllib.loads(capsys.readouterr().out)
    assert effective["runtime"]["seed"] == 9
    assert effective["embed"]["chunk_size"] == 12
    assert tomllib.loads((path / "effective_config.toml").read_text()) == effective


def test_cli_download_without_verification(cfg, tmp_path):
    for source in cfg["data"]["sources"].values():
        source["sha256"] = "wrong"
    config = tmp_path / "settings.toml"
    config.write_text(to_toml(cfg))
    arguments = ["download", "--config", str(config), "--no-verify"]
    assert main(arguments) == 0
    assert main(arguments) == 0
    from llmrank.io import read_json
    record = read_json(Path(cfg["runtime"]["work_dir"]) / "raw" / "manifest.json")
    assert all(value["status"] == "skipped" for value in record.values())


def test_unknown_file_key(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text("[data]\nmisspelled=1\n")
    with pytest.raises(ValueError, match="Unknown configuration key"):
        load_config(path)
