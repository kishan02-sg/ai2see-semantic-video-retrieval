"""Probe the opposite order with the same two normalized event descriptions."""
import argparse
from pathlib import Path

from main import read_queries, search_one, write_json
from rejection import DEFAULT_RULE, DEFAULT_THRESHOLDS, load_policy
from retrieval import SearchIndex
from temporal import parse_temporal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    index = SearchIndex(args.index)
    policy = load_policy(DEFAULT_RULE, DEFAULT_THRESHOLDS)
    checks = []
    for query in read_queries(args.queries):
        seq = parse_temporal(query["text"])
        if seq is None:
            continue
        reverse = {"id": query["id"], "text": f"{seq.second} before {seq.first}"}
        _, original = search_one(index, query, policy)
        _, opposite = search_one(index, reverse, policy)
        if [e["text"] for e in opposite["events"]] != [seq.second, seq.first]:
            raise ValueError("Reverse probe changed the event texts")
        if original["ordered_pair"] and opposite["ordered_pair"]:
            def moments(record):
                return [(e["video_id"], e["time_s"]) for e in record["events"]]
            if moments(original) == moments(opposite):
                raise ValueError("Identical moments returned in both directions")
        checks.append({"id": query["id"], "reversed_query": reverse["text"], "result": opposite})
    write_json(args.out, checks)


if __name__ == "__main__":
    main()
