# llmrank

Standalone Python 3.12 tools for preparing the TREC 2025 Million LLMs track data and
reproducing the results. No data or model weights are bundled.

## Install

```bash
cd llm-ranking
pip install -e ".[embeddings,training]"
```

## Models

The code loads four Hugging Face models at the revisions pinned in `configs/default.toml`
and, by default, only from the local cache (`local_files_only = true`). Download them once
before running.

> [!IMPORTANT]
> Llama-3.2 is gated, so first accept Meta's license on its model page and log in.

```bash
huggingface-cli login
huggingface-cli download meta-llama/Llama-3.2-1B-Instruct --revision 9213176726f574b556790deb65791e0c5aa438b6
huggingface-cli download BAAI/bge-large-en --revision abe7d9d814b775ca171121fb03f394dc42974275
huggingface-cli download BAAI/bge-large-en-v1.5 --revision d4aa6901d3a41ba39fb536a557fa166f842b0e09
huggingface-cli download sentence-transformers/all-mpnet-base-v2 --revision e8c3b32edf5434bc2275fc9bab85f82640a19130
```

Alternatively, pass `--set 'model.local_files_only=false' --set 'embed.local_files_only=false'`
to let the first run download them.

## Pipeline

```bash
llmrank download                      # official files, checked against SHA-256
llmrank prepare                       # tables, folds, LLM split, tie order
llmrank embed --encoder bge           # query and response vectors
llmrank embed --encoder bge-v1.5      # paraphrase filter for Stage 1
llmrank embed --encoder mpnet         # kNN router
llmrank evidence                      # top-K evidence pairs per (query, LLM)
```

`download` uses the Google Drive links listed on https://trec-mllm.github.io/2025.html.
If a link changes, pass `--url-<file>` (`discovery_data_1`, `discovery_data_2`,
`dev_data`, `dev_qrels`), or use `--from-dir DIR` for files downloaded by hand.

Stage 1 (needed by the evidence methods):

```bash
llmrank stage1 --setting all-llm --k 5
llmrank stage1 --setting new-llm --k {0,3,5,10}
llmrank stage1 --setting new-llm --k 5 --llm-slot none
```

Run a method over all five folds, then evaluate:

```bash
llmrank run --setting all-llm --method <method> [options]
llmrank evaluate --setting all-llm --reference evidence-k5-token
```

| Setting | Methods |
|---|---|
| `all-llm` | `random`, `answer-rate`, `avg-relevance`, `avg-rank`, `knn`, `response-match`, `evidence --k 5`, `evidence --k 5 --no-stage1` |
| `new-llm` | `random`, `answer-rate`, `response-match`, `evidence --k {0,3,5,10}`, `evidence --k 5 --llm-slot none`, `evidence --k 5 --llm-slot answer-rate` |

In `new-llm`, models train on the 905 existing LLMs and are evaluated on the 226 new
LLMs alone and on all 1,131 LLMs. `evaluate` reports nDCG@10 with 95% bootstrap
intervals and, with `--reference`, paired differences with bootstrap intervals.

Efficiency and cost:

```bash
llmrank efficiency                                                 # one-query latency, scoring batch size 2048
llmrank cost --llms llm_0484 llm_0734 llm_0891 llm_0213 llm_0007   # per-LLM encoding, pair preparation and training times
```

Efficiency measures N = 1, 2, 4, ..., 1024, 1131 (override with `--n-values`),
writing `timings.csv` and `summary.json` to `work/efficiency/`.
Cost writes `per_llm.csv`, `timings.csv`, and `summary.json` to `work/cost/`.
Real mode (default) times the trained fold-0 all-LLM k=5 model with all real response pools on the GPU and 10 warm-up + 100 timed dev queries.
`--pools synthetic` uses random response vectors and a randomly initialized model of the same architecture; it needs no trained run.
These five LLMs are those at the minimum, 25th percentile, median, 75th percentile
and maximum number of Stage 1 targets, as reported in the paper.

## Configuration

All parameters and their defaults are in `configs/default.toml`. Precedence:
`default.toml` < `--config FILE` < `--set section.key=value` < `--seed`, `--work-dir`,
`--device`. The default seed is 42.

```bash
llmrank show-config --set 'stage2.max_epochs=5' --seed 43
```

Each output directory stores the `effective_config.toml` it was produced with.
Existing vectors, evidence caches, Stage 1 weights, and response-match scores are
reused. Runs and benchmark reports can be overwritten. Interrupted `stage1` and
`run --method evidence` commands continue with `--resume`; embedding chunks resume
automatically. Resume requires matching saved configuration sections.

## Outputs

Everything is written under `--work-dir` (default `./work`):

```text
raw/  prepared/  vectors/  evidence/  stage1/
runs/<setting>/<method>/fold<k>/      predictions and run records
eval/<setting>/                       table.md, summary.json, per_query.csv
efficiency/  cost/
```

## Testing

```bash
python -m pytest -q tests
```

`--smoke` runs any command on a small subset (20 queries, 40 LLMs, 200 discovery
queries) with a tiny random model. Add `--set 'embed.backend="hash"'` to skip encoder
downloads. Smoke results only check that the pipeline runs.

## Resources

A single GPU is assumed. Encoding all responses takes several hours and tens of
gigabytes of disk. Stage 1 takes about a day in the all-LLM setting; each Stage 2
run takes several hours over five folds.

## License

MIT; see `LICENSE`.
