import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from time import perf_counter

from retrieval import SearchIndex, build_index


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def positive_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return parsed


def read_queries(path):
    queries = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(queries, list):
        raise ValueError("Queries must be a JSON array")
    for query in queries:
        if (not isinstance(query, dict) or not isinstance(query.get("id"), (str, int))
                or not isinstance(query.get("text"), str) or not query["text"].strip()):
            raise ValueError("Each query needs an id and non-empty text")
    return queries


def search_batch(args):
    queries = read_queries(args.queries)
    answers, elapsed_ms = [], []
    if queries:
        index = SearchIndex(args.index)
        index.search(queries[0]["text"])  # Warm model and search path outside measurement.
        for repeat in range(args.benchmark_repeats):
            for query in queries:
                start = perf_counter()
                best = index.search(query["text"])[0]
                elapsed_ms.append((perf_counter() - start) * 1000)
                if repeat == 0:
                    answers.append({"id": query["id"], "status": "FOUND", **best})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(answers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "queries": len(answers),
        "warm_query_runs": len(elapsed_ms),
        "warm_query_median_ms": round(statistics.median(elapsed_ms), 3) if elapsed_ms else None,
    }, indent=2), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="CPU CLIP video retrieval")
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Build a disk-backed MP4 frame index")
    index.add_argument("--videos", required=True, type=Path)
    index.add_argument("--out", required=True, type=Path)
    index.add_argument("--sample-interval", default=0.5, type=positive_float, metavar="SECONDS")
    index.add_argument("--batch-size", default=8, type=positive_int)

    search = commands.add_parser("search", help="Write one best result per JSON query")
    search.add_argument("--index", required=True, type=Path)
    search.add_argument("--queries", required=True, type=Path)
    search.add_argument("--out", required=True, type=Path)
    search.add_argument("--benchmark-repeats", default=1, type=positive_int)

    query = commands.add_parser("query", help="Print ranked frames for one text query")
    query.add_argument("--index", required=True, type=Path)
    query.add_argument("--text", required=True)
    query.add_argument("--top-k", default=5, type=positive_int)

    sheet = commands.add_parser("contact-sheet", help="Render answer frames to a local image")
    sheet.add_argument("--videos", required=True, type=Path)
    sheet.add_argument("--answers", required=True, type=Path)
    sheet.add_argument("--out", default=Path("data/contact-sheet.png"), type=Path)

    args = parser.parse_args()
    try:
        if args.command == "index":
            metrics = build_index(args.videos, args.out, args.sample_interval, args.batch_size)
            print(json.dumps(metrics, indent=2))
        elif args.command == "search":
            search_batch(args)
        elif args.command == "query":
            if not args.text.strip():
                raise ValueError("Query text must not be empty")
            print(json.dumps(SearchIndex(args.index).search(args.text, args.top_k), indent=2))
        elif args.command == "contact-sheet":
            from contact_sheet import render_contact_sheet

            render_contact_sheet(args.videos, args.answers, args.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
