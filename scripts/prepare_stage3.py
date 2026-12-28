import argparse
import json
from pathlib import Path
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description="Append the Stage 3 queries to the Stage 2 list")
    parser.add_argument("--previous-queries", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    queries = json.loads(args.previous_queries.read_text(encoding="utf-8-sig"))
    with ZipFile(args.packet) as packet:
        queries.extend(json.loads(packet.read("queries.json").decode("utf-8-sig")))
    if len({query["id"] for query in queries}) != len(queries):
        parser.error("query IDs must be unique")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(queries, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(queries)} queries to {args.out}")


if __name__ == "__main__":
    main()
