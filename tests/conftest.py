import json

import pytest

from llmrank.config import load_config
from llmrank.data.download import download, sha256_file
from llmrank.data.prepare import prepare


def pytest_configure(config):
    (config.rootpath / "work").mkdir(exist_ok=True)


@pytest.fixture
def raw_inputs(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    models = [f"model_{i:02d}" for i in range(8)]
    dev = {f"q{i:02d}": f"development subject term{i}" for i in range(20)}
    (source / "llm_dev_data.tsv").write_text(
        "".join(f"{q}\t{text}\n" for q, text in reversed(list(dev.items()))))
    (source / "llm_dev_qrels.txt").write_text("".join(
        f"{q} 0 {m} {2 if j == i % len(models) else 1 if j == (i + 1) % len(models) else 0}\n"
        for i, q in enumerate(dev) for j, m in enumerate(models)))

    def responses(i):
        return {m: " No result found " if j == 0 else "I don't know the answer." if j == 1
                else "" if j == 2 else f"Response text subject {i} candidate {j}"
                for j, m in enumerate(models)}

    first = {f"d{i:02d}": {"query": f"discovery document topic{i}", "responses": responses(i)}
             for i in range(15)}
    second = {f"d{i:02d}": {"query": f"discovery document topic{i}", "responses": responses(i)}
              for i in range(15, 30)}
    first["collision"] = {"query": "conflicting first text", "responses": responses(100)}
    second["collision"] = {"query": "conflicting second text", "responses": responses(101)}
    first["identical"] = second["identical"] = {"query": "identical overlapping record", "responses": responses(102)}
    second["near"] = {"query": dev["q00"], "responses": responses(103)}
    for name, data in (("llm_discovery_data_1.json", first), ("llm_discovery_data_2.json", second)):
        (source / name).write_text(json.dumps(data))
    return source


@pytest.fixture
def cfg(raw_inputs, tmp_path):
    result = load_config(work_dir=str(tmp_path / "work"), smoke=True,
                         overrides=['embed.backend="hash"', "embed.chunk_size=17", "embed.cpu_threads=1"])
    result["download"]["from_dir"] = str(raw_inputs)
    for source in result["data"]["sources"].values():
        source["sha256"] = sha256_file(raw_inputs / source["filename"])
    return result


@pytest.fixture
def prepared(cfg):
    download(cfg)
    prepare(cfg)
    return cfg
