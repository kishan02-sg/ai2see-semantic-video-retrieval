import argparse
import json
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from main import positive_int, read_queries, write_json
from retrieval import INDEX_FILENAME, ClipEncoder


def pair_cached_views(center_dir, letterbox_dir):
    with (
        np.load(center_dir / INDEX_FILENAME, allow_pickle=False) as center,
        np.load(letterbox_dir / INDEX_FILENAME, allow_pickle=False) as letterbox,
    ):
        a = json.loads(center["metadata"].item())
        b = json.loads(letterbox["metadata"].item())
        if a.get("view_names") != ["center"] or b.get("view_names") != ["full"]:
            raise ValueError("Use Stage 2 center and letterbox indexes")
        for key in ("model_id", "model_revision", "sample_interval_s"):
            if a[key] != b[key]:
                raise ValueError(f"Cached indexes differ in {key}")
        for key in ("video_ids", "timestamps"):
            if not np.array_equal(center[key], letterbox[key]):
                raise ValueError(f"Cached indexes have different {key}")

        paired = np.stack((center["embeddings"], letterbox["embeddings"]), axis=1)
        metadata = {**a, "view_strategy": "center-letterbox-ablation", "view_names": ["center", "full"]}
        return {
            "embeddings": paired.reshape(-1, paired.shape[-1]),
            "video_ids": center["video_ids"],
            "timestamps": center["timestamps"],
            "boxes": np.concatenate((center["boxes"], letterbox["boxes"]), axis=1),
            "metadata": json.dumps(metadata),
        }


def evaluate(index, encoder, queries, reduce_scores, repeats):
    def search(query):
        view_scores = (index["embeddings"] @ encoder.text(query["text"])).reshape(-1, 2)
        scores = reduce_scores(view_scores, axis=1)
        row = int(scores.argmax())
        return {
            "id": query["id"],
            "status": "FOUND",
            "video_id": str(index["video_ids"][row]),
            "time_s": round(float(index["timestamps"][row]), 3),
            "score": round(float(scores[row]), 6),
        }

    search(queries[0])
    results, elapsed_ms = [], []
    for repeat in range(repeats):
        for query in queries:
            started = perf_counter()
            answer = search(query)
            elapsed_ms.append((perf_counter() - started) * 1000)
            if repeat == 0:
                results.append(answer)
    return results, {
        "warm_query_runs": len(elapsed_ms),
        "warm_query_median_ms": round(median(elapsed_ms), 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate score fusion using two cached feature indexes")
    parser.add_argument("--center", type=Path, required=True)
    parser.add_argument("--letterbox", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--benchmark-repeats", type=positive_int, default=5)
    args = parser.parse_args()

    index = pair_cached_views(args.center, args.letterbox)
    queries = read_queries(args.queries)
    if not queries:
        parser.error("at least one query is required for the benchmark")
    metadata = json.loads(index["metadata"])
    encoder = ClipEncoder(metadata["model_id"], metadata["model_revision"])
    packed = BytesIO()
    np.savez(packed, **index)
    metrics = {
        "frames": len(index["timestamps"]),
        "embedded_views": len(index["embeddings"]),
        "packed_index_bytes": packed.tell(),
    }
    for name, reduction in (("max", np.max), ("mean", np.mean)):
        answers, metrics[name] = evaluate(index, encoder, queries, reduction, args.benchmark_repeats)
        write_json(args.out / f"fusion-{name}.json", answers)
    write_json(args.out / "fusion-metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
