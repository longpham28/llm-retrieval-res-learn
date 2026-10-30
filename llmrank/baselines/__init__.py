"""Extensible baseline registry."""

from dataclasses import dataclass
from typing import Callable

from .knn import knn_scores
from .response_match import response_scores
from .simple import answer_rate, avg_rank, avg_relevance, random_scores


@dataclass(frozen=True)
class Method:
    build: Callable
    settings: tuple[str, ...] = ("all-llm", "new-llm")
    training_labels: bool = False
    parameter: str | None = None
    encoder: str | None = None
    ensemble: bool = False


METHODS = {
    "random": Method(lambda c: {s: random_scores(c["models"], s)
                      for s in c["cfg"]["baselines"]["random"]["seeds"]}, ensemble=True),
    "answer-rate": Method(lambda c: {0: answer_rate(c["stats"], c["models"])}),
    "avg-relevance": Method(lambda c: {0: avg_relevance(c["training"], c["models"])},
                             settings=("all-llm",), training_labels=True),
    "avg-rank": Method(lambda c: {0: avg_rank(c["training"], c["models"])},
                        settings=("all-llm",), training_labels=True),
    "knn": Method(lambda c: knn_scores(c["queries"].query_id, c["vectors"], c["training"],
                  c["models"], c["cfg"]["baselines"]["knn"]["k_values"]),
                  settings=("all-llm",), training_labels=True, parameter="k", encoder="mpnet"),
    "response-match": Method(lambda c: c["response_scores"], parameter="J", encoder="bge"),
}


__all__ = ["METHODS", "Method", "response_scores"]
