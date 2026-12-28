import argparse
import json
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from zipfile import ZipFile


def prepare(packets, output):
    videos = output / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    queries, video_ids = [], set()
    for stage, path in enumerate(packets, start=1):
        with ZipFile(path) as packet:
            queries.extend(json.loads(packet.read("queries.json")))
            (output / f"CREDIT-stage{stage}.txt").write_bytes(packet.read("CREDIT.txt"))
            for entry in packet.infolist():
                member = PurePosixPath(entry.filename)
                if member.parent != PurePosixPath("videos") or member.suffix.lower() != ".mp4":
                    continue
                if member.stem in video_ids:
                    raise ValueError(f"Duplicate video ID {member.stem}")
                video_ids.add(member.stem)
                with packet.open(entry) as source, (videos / member.name).open("wb") as target:
                    copyfileobj(source, target)

    if len({query["id"] for query in queries}) != len(queries):
        raise ValueError("The packets contain duplicate query IDs")
    (output / "queries.json").write_text(json.dumps(queries, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(video_ids)} videos and {len(queries)} queries in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine the two local AI2SEE packets")
    parser.add_argument("stage1", type=Path)
    parser.add_argument("stage2", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/stage2"))
    args = parser.parse_args()
    prepare((args.stage1, args.stage2), args.out)
