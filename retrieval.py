import json
import math
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import av
import numpy as np
import torch
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

from rejection import temporal_mean
from views import DEFAULT_VIEW_STRATEGY, VIEW_NAMES, frame_views, max_over_views


MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
MODEL_CACHE = Path(__file__).resolve().parent / ".model-cache"
INDEX_FILENAME = "frames.npz"


class ClipEncoder:
    def __init__(self, model_id=MODEL_ID, revision=MODEL_REVISION):
        options = {"revision": revision, "cache_dir": MODEL_CACHE, "token": False}
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.image_processor = CLIPImageProcessor.from_pretrained(model_id, **options)
        self.tokenizer = CLIPTokenizerFast.from_pretrained(model_id, **options)
        self.model = CLIPModel.from_pretrained(model_id, use_safetensors=False, **options)
        self.model.to("cpu").eval()

    @torch.inference_mode()
    def images(self, images, *, letterboxed=False):
        options = {"do_resize": False, "do_center_crop": False} if letterboxed else {}
        inputs = self.image_processor(images=images, return_tensors="pt", **options)
        features = self.model.get_image_features(**inputs)
        return torch.nn.functional.normalize(features, dim=-1).numpy()

    @torch.inference_mode()
    def text(self, query):
        inputs = self.tokenizer(query, truncation=True, return_tensors="pt")
        features = self.model.get_text_features(**inputs)
        return torch.nn.functional.normalize(features, dim=-1).numpy()[0]


def video_files(directory):
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() == ".mp4"
    )


def video_frames(path):
    """Yield elapsed presentation time and decoded frame in display order."""
    with av.open(path) as clip:
        if not clip.streams.video:
            raise ValueError(f"No video stream in {path.name}")
        stream = clip.streams.video[0]
        start = clip.start_time / av.time_base if clip.start_time is not None else None
        for frame in clip.decode(stream):
            if frame.time is None:
                continue
            if start is None:
                start = frame.time
            yield max(0.0, frame.time - start), frame


def sample_frames(path, interval):
    next_time = 0.0
    for time_s, frame in video_frames(path):
        if time_s + 1e-9 < next_time:
            continue
        yield time_s, frame.to_image()
        next_time = (math.floor((time_s + 1e-9) / interval) + 1) * interval


def build_index(videos, output, interval, batch_size, view_strategy=DEFAULT_VIEW_STRATEGY):
    paths = video_files(videos)
    if not paths:
        raise ValueError(f"No MP4 files found in {videos}")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError("MP4 filenames must have unique video IDs")

    model_started = perf_counter()
    encoder = ClipEncoder()
    model_load_s = perf_counter() - model_started
    started = perf_counter()
    view_names = VIEW_NAMES[view_strategy]
    image_size = encoder.image_processor.crop_size["height"]
    letterboxed = view_strategy != "center"
    embeddings, video_ids, timestamps, boxes = [], [], [], []
    frame_counts = {}
    decode_s = embed_s = 0.0

    def encode_batch(images):
        nonlocal embed_s
        tick = perf_counter()
        embeddings.append(encoder.images(images, letterboxed=letterboxed))
        embed_s += perf_counter() - tick
        images.clear()

    for path in paths:
        batch = []
        frame_counts[path.stem] = 0
        tick = perf_counter()
        for time_s, image in sample_frames(path, interval):
            decode_s += perf_counter() - tick
            views = frame_views(image, view_strategy, image_size)
            video_ids.append(path.stem)
            timestamps.append(time_s)
            boxes.append([box for box, _ in views])
            frame_counts[path.stem] += 1
            for _, view in views:
                batch.append(view)
                if len(batch) == batch_size:
                    encode_batch(batch)
            tick = perf_counter()
        decode_s += perf_counter() - tick
        if batch:
            encode_batch(batch)
        if not frame_counts[path.stem]:
            raise ValueError(f"No decoded frames with timestamps in {path.name}")

    metadata = {
        "format_version": 2,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "sample_interval_s": interval,
        "batch_size": batch_size,
        "frames_per_video": frame_counts,
        "view_strategy": view_strategy,
        "view_names": view_names,
    }
    output.mkdir(parents=True, exist_ok=True)
    destination = output / INDEX_FILENAME
    with NamedTemporaryFile(dir=output, suffix=".npz", delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        np.savez(
            temp_path,
            embeddings=np.concatenate(embeddings),
            video_ids=np.asarray(video_ids),
            timestamps=np.asarray(timestamps),
            boxes=np.asarray(boxes, dtype=np.int32),
            metadata=json.dumps(metadata),
        )
        temp_path.replace(destination)
    finally:
        temp_path.unlink(missing_ok=True)
    return {
        **metadata,
        "frames": len(timestamps),
        "embedded_views": len(timestamps) * len(view_names),
        "index_bytes": destination.stat().st_size,
        "indexing_s": round(perf_counter() - started, 3),
        "decode_s": round(decode_s, 3),
        "embed_s": round(embed_s, 3),
        "model_load_s": round(model_load_s, 3),
    }


class SearchIndex:
    def __init__(self, directory, *, cache_text=True):
        with np.load(directory / INDEX_FILENAME, allow_pickle=False) as saved:
            metadata = json.loads(saved["metadata"].item())
            version = metadata["format_version"]
            if version not in (1, 2):
                raise ValueError("Unsupported index format. Rebuild the index.")
            self.embeddings = saved["embeddings"]
            self.video_ids = saved["video_ids"]
            self.timestamps = saved["timestamps"]
            self.view_names = metadata.get("view_names", VIEW_NAMES["center"])
            self.boxes = saved["boxes"] if version == 2 else None
        started = perf_counter()
        self.encoder = ClipEncoder(metadata["model_id"], metadata["model_revision"])
        self.model_load_s = perf_counter() - started
        self.text_features = lru_cache(maxsize=256 if cache_text else 0)(self.encoder.text)

    def timeline(self, text):
        view_scores = (self.embeddings @ self.text_features(text)).reshape(-1, len(self.view_names))
        return max_over_views(view_scores)

    def search(self, text, top_k=1, *, include_view=False, include_statistics=False):
        scores, winners = self.timeline(text)
        if top_k == 1:
            rows = [int(scores.argmax())]
        else:
            rows = np.argsort(-scores, kind="stable")[:top_k]
        statistics = {}
        if include_statistics:
            s_top = float(scores[rows[0]])
            statistics = {
                "s_top": s_top,
                "margin": s_top - float(np.median(scores)),
                "mean_2s": temporal_mean(scores, self.video_ids, self.timestamps, rows[0]),
            }
        results = []
        for row in rows:
            result = {
                "video_id": str(self.video_ids[row]),
                "time_s": round(float(self.timestamps[row]), 3),
                "score": round(float(scores[row]), 6),
                **statistics,
            }
            if include_view:
                winner = winners[row]
                result["view"] = self.view_names[winner]
                result["box"] = self.boxes[row, winner].tolist() if self.boxes is not None else None
            results.append(result)
        return results
