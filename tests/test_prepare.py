from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from llmrank.data.prepare import (assign_discovery_splits, assign_query_folds, discovery_records,
                                  llm_split, near_duplicates, prepare, response_category, tie_permutation)
from llmrank.data.download import download
from llmrank.io import read_json


def test_fold_order_is_first_qrels_occurrence():
    ids = pd.Series(["z", "a", "b", "z", "c", "d", "e", "f"])
    expected = ids.astype("string").drop_duplicates().sample(frac=1, random_state=42).reset_index(drop=True)
    assert assign_query_folds(ids) == {q: i % 5 for i, q in enumerate(expected)}
    official_size = assign_query_folds([str(i) for i in range(342)])
    assert [list(official_size.values()).count(i) for i in range(5)] == [69, 69, 68, 68, 68]


def test_discovery_and_model_partitions():
    ids = [f"id{i:04d}" for i in range(1131)]
    existing, new = llm_split(reversed(ids))
    assert new == sorted(np.random.default_rng(42).permutation(sorted(ids))[:226].tolist())
    assert len(existing) == 905 and not set(existing) & set(new)
    assert tie_permutation(ids) == np.random.default_rng(2027).permutation(sorted(ids)).tolist()
    assignments = assign_discovery_splits(ids[:100])
    expected = np.random.default_rng(42).permutation(sorted(ids[:100]))
    assert assignments == {q: "train" if i < 90 else "val" for i, q in enumerate(expected)}


@pytest.mark.parametrize("text,expected", [
    (" No result found\n", "no_result"), ("no result found", "informative"),
    ("No result found here", "informative"), (" ", "empty"),
    ("I do not have the knowledge needed.", "refusal"),
    ("Unfortunately, You are not able to answer this.", "refusal"),
    ("You can't provide information.", "refusal"),
    ("I don't know. Additional content.", "refusal"),
    ("The phrase I don't know appears here.", "informative"),
    ("I am unable to provide this.", "refusal"), ("A normal response", "informative")])
def test_response_categories(text, expected):
    assert response_category(text) == expected


def test_streaming_json_small_chunks(tmp_path):
    data = {"a": {"query": "hello } , \" unicode λ", "responses": {"m": "text"}}, "b": {"query": "other"}}
    path = tmp_path / "discovery.json"
    path.write_text(json.dumps(data, ensure_ascii=False))
    assert dict(discovery_records(path, 3)) == data
    path.write_text('{"a": {}, "a": {}} trailing')
    with pytest.raises(ValueError):
        list(discovery_records(path, 2))


def test_near_duplicates_fit_discovery_only():
    discovery = pd.DataFrame({"query_id": ["d1", "d0"], "query": ["other topic", "precise shared words"]})
    dev = pd.DataFrame({"query_id": ["q0"], "query": ["precise shared words"]})
    assert list(near_duplicates(discovery, dev)) == ["d0"]


def test_prepare_exclusions_counts_and_rates(prepared):
    root = Path(prepared["runtime"]["work_dir"]) / "prepared"
    summary = read_json(root / "summary.json")
    assert summary["counts"]["discovery_queries"] == 30
    assert summary["counts"]["fold_sizes"] == [4] * 5
    exclusions = read_json(root / "exclusions.json")
    assert exclusions["overlapping_ids"] == ["collision", "identical"]
    assert list(exclusions["near_duplicates"]) == ["near"]
    discovery = pd.read_parquet(root / "discovery.parquet")
    assert set(discovery.query_id) == {f"d{i:02d}" for i in range(30)}
    stats = pd.read_parquet(root / "llm_stats.parquet").set_index("model")
    assert stats.answer_rate.tolist() == [0, 0, 0, 1, 1, 1, 1, 1]
    responses = pd.read_parquet(root / "responses.parquet")
    assert len(responses) == 30 * 8
    assert " No result found " in responses.response.tolist()
    rank = pd.read_parquet(root / "rank.parquet")
    assert rank.query_id.drop_duplicates().iloc[0] == "q00"
    assert read_json(root / "splits.json")["query_folds"] == assign_query_folds(rank.query_id)
    assert prepare(prepared) == summary
    pd.testing.assert_frame_equal(pd.read_parquet(root / "rank.parquet"), rank)
    pd.testing.assert_frame_equal(pd.read_parquet(root / "responses.parquet"), responses)



@pytest.mark.parametrize("discovery_limit", [12, 200])
def test_discovery_split_precedes_near_duplicates_and_smoke(cfg, raw_inputs, discovery_limit):
    paths = [raw_inputs / cfg["data"]["sources"][key]["filename"]
             for key in ("discovery_data_1", "discovery_data_2")]
    records = [json.loads(path.read_text()) for path in paths]
    eligible = [f"d{i:02d}" for i in range(30)] + ["near"]
    shuffled = np.random.default_rng(42).permutation(sorted(eligible))
    assigned = {q: "train" if i < 28 else "val" for i, q in enumerate(shuffled)}
    excluded = {str(shuffled[0]), str(shuffled[-1]), "near"}
    for path, data in zip(paths, records):
        for query_id in excluded & data.keys():
            data[query_id]["query"] = "development subject term0"
        path.write_text(json.dumps(data))
    cfg["download"]["verify"] = False
    cfg["smoke"]["discovery_queries"] = discovery_limit
    download(cfg)
    summary = prepare(cfg)
    retained = sorted(set(eligible) - excluded)[:discovery_limit]
    expected = {q: assigned[q] for q in retained}
    assert set(assigned[q] for q in excluded) == {"train", "val"}
    assert expected != assign_discovery_splits(retained)
    with_overlap = assign_discovery_splits(eligible + ["collision", "identical"])
    assert expected != {q: with_overlap[q] for q in retained}
    root = Path(cfg["runtime"]["work_dir"]) / "prepared"
    discovery = pd.read_parquet(root / "discovery.parquet")
    assert dict(zip(discovery.query_id, discovery.split)) == expected
    assert read_json(root / "splits.json")["discovery_splits"] == expected
    exclusions = read_json(root / "exclusions.json")
    assert set(exclusions["near_duplicates"]) == excluded
    assert exclusions["counts_per_split"] == {
        split: sum(assigned[q] == split for q in excluded) for split in ("train", "val")}
    assert summary["counts"]["discovery_splits"] == {
        split: list(expected.values()).count(split) for split in ("train", "val")}
    responses = pd.read_parquet(root / "responses.parquet")
    assert responses.groupby("query_id").split.nunique().eq(1).all()
    assert responses.groupby("query_id").split.first().to_dict() == expected


def test_full_count_assertions(cfg):
    download(cfg)
    cfg["runtime"]["smoke"] = False
    with pytest.raises(ValueError, match="Dataset counts differ"):
        prepare(cfg)
