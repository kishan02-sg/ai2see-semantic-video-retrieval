import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from time import perf_counter

from rejection import DEFAULT_RULE, DEFAULT_THRESHOLDS, RUNTIME_RULES, load_policy
from retrieval import SearchIndex, build_index
from temporal import parse_temporal, sequence_answer
from views import DEFAULT_VIEW_STRATEGY, VIEW_NAMES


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


def write_json(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def search_one(index, query, policy, *, single_prompt=False, include_view=False):
    sequence = None if single_prompt else parse_temporal(query["text"])
    if sequence:
        scores = [index.timeline(text)[0] for text in (sequence.first, sequence.second)]
        return sequence_answer(query["id"], sequence, scores, index.video_ids, index.timestamps, policy)
    best = index.search(query["text"], include_view=include_view, include_statistics=True)[0]
    result = policy.answer(query["id"], best)
    return result, {"id": query["id"], "status": result["status"], **best}


def search_batch(args):
    if args.details_out and args.out.resolve() == args.details_out.resolve():
        raise ValueError("--details-out must differ from --out")
    queries = read_queries(args.queries)
    policy = load_policy(args.rejection, args.thresholds)
    answers, details, elapsed_ms = [], [], []
    if queries:
        index = SearchIndex(args.index, cache_text=not args.no_text_cache)
        if args.benchmark_repeats > 1:
            for query in queries:
                search_one(index, query, policy, single_prompt=args.single_prompt)
        for repeat in range(args.benchmark_repeats):
            save_details = repeat == 0 and args.details_out is not None
            for query in queries:
                start = perf_counter()
                result, detail = search_one(index, query, policy, single_prompt=args.single_prompt,
                                            include_view=save_details)
                elapsed_ms.append((perf_counter() - start) * 1000)
                if repeat == 0:
                    if save_details:
                        details.append(detail)
                    answers.append(result)

    write_json(args.out, answers)
    if args.details_out:
        write_json(args.details_out, details)
    print(json.dumps({
        "queries": len(answers),
        "query_runs": len(elapsed_ms),
        "full_warmup_pass": args.benchmark_repeats > 1,
        "query_median_ms": round(statistics.median(elapsed_ms), 3) if elapsed_ms else None,
    }, indent=2), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="CPU CLIP video retrieval")
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="Build a disk-backed MP4 frame index")
    index.add_argument("--videos", required=True, type=Path)
    index.add_argument("--out", required=True, type=Path)
    index.add_argument("--sample-interval", default=0.5, type=positive_float, metavar="SECONDS")
    index.add_argument("--batch-size", default=8, type=positive_int)
    index.add_argument(
        "--view-strategy", default=DEFAULT_VIEW_STRATEGY, choices=VIEW_NAMES,
        help=f"frame preprocessing strategy (default: {DEFAULT_VIEW_STRATEGY})",
    )

    search = commands.add_parser("search", help="Write one best result per JSON query")
    search.add_argument("--index", required=True, type=Path)
    search.add_argument("--queries", required=True, type=Path)
    search.add_argument("--out", required=True, type=Path)
    search.add_argument("--benchmark-repeats", default=1, type=positive_int)
    search.add_argument("--details-out", type=Path, help="Save raw candidates and temporal evidence")
    search.add_argument("--single-prompt", action="store_true", help="Reproduce pre-Stage 4 rankings")
    search.add_argument("--no-text-cache", action="store_true", help="Encode even repeated text")
    search.add_argument("--rejection", choices=RUNTIME_RULES, default=DEFAULT_RULE,
                        help=f"gate applied after ranking (default: {DEFAULT_RULE})")
    search.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)

    query = commands.add_parser("query", help="Print ranked frames for one text query")
    query.add_argument("--index", required=True, type=Path)
    query.add_argument("--text", required=True)
    query.add_argument("--top-k", default=5, type=positive_int)
    query.add_argument("--show-view", action="store_true", help="Include each winning view and source box")

    sheet = commands.add_parser("contact-sheet", help="Render answer frames to a local image")
    sheet.add_argument("--videos", required=True, type=Path)
    sheet.add_argument("--answers", required=True, type=Path)
    sheet.add_argument("--out", default=Path("data/contact-sheet.png"), type=Path)

    args = parser.parse_args()
    try:
        if args.command == "index":
            metrics = build_index(args.videos, args.out, args.sample_interval, args.batch_size, args.view_strategy)
            print(json.dumps(metrics, indent=2))
        elif args.command == "search":
            search_batch(args)
        elif args.command == "query":
            if not args.text.strip():
                raise ValueError("Query text must not be empty")
            ranked = SearchIndex(args.index).search(args.text, args.top_k, include_view=args.show_view)
            print(json.dumps(ranked, indent=2))
        elif args.command == "contact-sheet":
            from contact_sheet import render_contact_sheet

            render_contact_sheet(args.videos, args.answers, args.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
