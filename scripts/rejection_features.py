"""Extract Stage 3 diagnostics without reading any labels or changing the ranking."""
import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np

from main import read_queries, write_json
from rejection import temporal_mean, window_mask
from retrieval import ClipEncoder, INDEX_FILENAME
from views import VIEW_NAMES


def decompose(text):
    """Approximate noun, appearance and predicate with a fixed English grammar."""
    body = re.sub(r"^(?:find|show|locate)\s+(?:(?:a|an|the)\s+)?", "", text.lower().strip()).rstrip(".?!")
    # Avoid interpreting noun modifiers like "parking lot" as the action.
    action = re.search(r"\b(?:(?!(?:parking|waiting|folding|freestanding)\b)\w+ing|seated|parked|reaches)\b", body)
    prefix = body[:action.start()].strip() if action else body
    subject = re.split(r"\s+(?:in|with|on|at|near|beside|across|by|behind|under|from|of)\s+", prefix, 1)[0]
    head = subject.split()[-1] if subject else body
    # Keep modifiers with their noun. For a generic human subject prefer a
    # clothing / appearance phrase, or the first object of the predicate.
    appearance = re.search(r"\b(?:in|wearing|with)\s+(.+)", prefix)
    attribute = subject
    if head in {"person", "someone", "man", "woman", "child"}:
        if appearance:
            attribute = appearance[1]
        elif action:
            attribute = re.split(r"\s+(?:near|between|beside|behind|at)\s+", body[action.end():].strip(), 1)[0]
            attribute = re.sub(r"^(?:on|in|toward|from)\s+", "", attribute)
    predicate = body[action.start():] if action else body[len(subject):].strip()
    return {"object": head, "attribute": attribute or body, "action": predicate or body}


def support(scores, videos, times, peak):
    same = videos == videos[peak]
    distance = np.abs(times - times[peak])
    top = float(scores[peak])
    result = {}
    for radius in (1, 2):
        window = window_mask(videos, times, peak, radius)
        result[f"mean_{radius}s"] = temporal_mean(scores, videos, times, peak, radius)
        result[f"count_{radius}s"] = int(np.sum(window & (scores.astype(float) >= top - 0.02))) - 1
    for percentile in (95, 99):
        result[f"gap_p{percentile}"] = top - float(np.percentile(scores.astype(float), percentile))
    far = ~same | (distance >= 5 - 1e-9)
    result["gap_far"] = top - float(scores[far].max()) if far.any() else 0.0
    return result


def agreement(scores, videos, times):
    peaks = {view: int(values.argmax()) for view, values in scores.items()}
    same_video = nearby = 0
    correlations = []
    for a, b in combinations(peaks, 2):
        i, j = peaks[a], peaks[b]
        if videos[i] == videos[j]:
            same_video += 1
            nearby += int(abs(times[i] - times[j]) <= 2 + 1e-9)
        correlations.append(float(np.corrcoef(scores[a], scores[b])[0, 1]))
    return {
        "video_pairs": same_video, "near_pairs": nearby,
        "correlation": sum(correlations) / len(correlations),
        "peaks": {
            view: {"video_id": str(videos[i]), "time_s": round(float(times[i]), 3)}
            for view, i in peaks.items()
        },
    }


def load_views(paths):
    embeddings = {}
    for view, path in paths.items():
        with np.load(path / INDEX_FILENAME, allow_pickle=False) as cache:
            meta = json.loads(cache["metadata"].item())
            if meta["view_names"] != list(VIEW_NAMES[view]):
                raise ValueError(f"Expected {view} index at {path}")
            model = (meta["model_id"], meta["model_revision"])
            if not embeddings:
                videos, times, expected = cache["video_ids"], cache["timestamps"], model
            elif (model != expected or not np.array_equal(videos, cache["video_ids"])
                  or not np.array_equal(times, cache["timestamps"])):
                raise ValueError("View indexes must have the same encoder and aligned frames")
            embeddings[view] = cache["embeddings"]
    return embeddings, videos, times, ClipEncoder(*expected)


def extract(query, embeddings, videos, times, encoder):
    text = encoder.text(query["text"])
    scores = {
        view: (matrix @ text).reshape(len(times), -1).max(axis=1)
        for view, matrix in embeddings.items()
    }
    base = scores["letterbox"]
    i = int(base.argmax())
    parts = decompose(query["text"])
    frame = embeddings["letterbox"][i]
    subscores = {key: float(frame @ encoder.text(value)) for key, value in parts.items()}
    return {
        "id": query["id"], "video_id": str(videos[i]), "time_s": round(float(times[i]), 3),
        "s_top": float(base[i]), "margin": float(base[i]) - float(np.median(base)),
        **support(base, videos, times, i), **agreement(scores, videos, times),
        "parts": parts, **subscores, "minimum": min(subscores.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for view in VIEW_NAMES:
        parser.add_argument(f"--{view}", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cache = load_views({view: getattr(args, view) for view in VIEW_NAMES})
    write_json(args.out, [extract(query, *cache) for query in read_queries(args.queries)])


if __name__ == "__main__":
    main()
