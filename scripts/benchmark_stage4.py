"""Run one comparison arm per fresh Python process, with identical public input."""
from time import perf_counter

START = perf_counter()

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from main import read_queries, search_one, write_json
from rejection import DEFAULT_RULE, DEFAULT_THRESHOLDS, load_policy
from retrieval import INDEX_FILENAME, SearchIndex
from temporal import parse_temporal


def summarize(samples):
    median, p95 = np.percentile(samples, [50, 95])
    return {"calls": len(samples), "p50_ms": round(float(median), 4), "p95_ms": round(float(p95), 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("single", "uncached", "cached"), required=True)
    parser.add_argument("--passes", type=int, default=8)
    args = parser.parse_args()
    if args.passes < 3:
        parser.error("Measure at least three complete passes")
    queries = read_queries(args.queries)
    if not queries:
        parser.error("Supply a nonempty query list")
    policy = load_policy(DEFAULT_RULE, DEFAULT_THRESHOLDS)
    started = perf_counter()
    index = SearchIndex(args.index, cache_text=args.mode == "cached")
    load_s = perf_counter() - started

    def run(query):
        return search_one(index, query, policy, single_prompt=args.mode == "single")

    first_pass = []
    for query in queries:
        first_pass.append(run(query))
        if len(first_pass) == 1:
            first_result_s = perf_counter() - START
    warmup_s = perf_counter() - START
    groups = ["temporal" if parse_temporal(q["text"]) else "ordinary" for q in queries]
    samples = []
    prior = index.text_features.cache_info()
    for _ in range(args.passes):
        durations = []
        for query, expected in zip(queries, first_pass, strict=True):
            tick = perf_counter()
            output = run(query)
            durations.append((perf_counter() - tick) * 1000)
            if output != expected:
                raise ValueError("Answer or evidence changed between passes")
        samples.append(durations)
    info = index.text_features.cache_info()
    timings = {"all": summarize(np.ravel(samples))}
    for group in sorted(set(groups)):
        timings[group] = summarize([ms for row in samples for ms, kind in zip(row, groups) if kind == group])
    report = {
        "mode": args.mode, "device": "cpu", "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "versions": {lib: version(lib) for lib in ("torch", "transformers", "numpy", "av", "Pillow")},
        "frames": len(index.timestamps), "index_bytes": (args.index / INDEX_FILENAME).stat().st_size,
        "model_load_s": round(index.model_load_s, 4), "index_and_model_load_s": round(load_s, 4),
        "cold_to_first_result_s": round(first_result_s, 4), "cold_through_full_warmup_s": round(warmup_s, 4),
        "warmup_passes": 1, "timed_passes": args.passes, "cache_capacity": info.maxsize,
        "timed_text_hits": info.hits - prior.hits, "timed_text_misses": info.misses - prior.misses,
        "timings": timings, "query_ids": [q["id"] for q in queries],
        "query_groups": groups, "elapsed_ms": [[round(ms, 6) for ms in row] for row in samples],
        "answers": [answer for answer, _ in first_pass],
    }
    write_json(args.out, report)
    print(json.dumps({k: v for k, v in report.items() if k not in
                      ("elapsed_ms", "query_ids", "query_groups", "answers")}, indent=2))


if __name__ == "__main__":
    main()
