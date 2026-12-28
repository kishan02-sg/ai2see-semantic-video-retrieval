"""Two-clause search over aligned, chronological score arrays."""
import re
from dataclasses import asdict, dataclass

import numpy as np

from rejection import temporal_mean


@dataclass(frozen=True)
class Sequence:
    first: str
    second: str
    target: int  # index of the requested event, in chronological order


def clean(text):
    return re.sub(r"^(?:find|show)\s+", "", text.strip(" \t\n,.?!"), flags=re.I).strip()


def resolve_location(event, other):
    # "there" refers to a destination in the other clause. Retain its setting
    # if a path is explicit, e.g. "across the plaza toward the fountain".
    path = re.search(r"(?:\bacross\s+(.+?)\s+)?\b(?:towards?|to)\s+(.+)$", other, re.I)
    if not path or not re.search(r"\bthere$", event, re.I):
        return event
    location = "at " + path[2]
    if path[1]:
        location += " on " + path[1]
    return re.sub(r"\bthere$", lambda _: location, event, flags=re.I)


def parse_temporal(text):
    text = clean(text)
    prefix = re.fullmatch(r"after\s+(.+?),\s*(.+)", text, flags=re.I)
    if prefix:
        first, second = map(clean, prefix.groups())
        target = 1
    else:
        match = re.fullmatch(r"(.+?)\s+(before|after|then)\s+(.+)", text, flags=re.I)
        if not match:
            return None
        first, op, second = match.groups()
        first, second = clean(first), clean(second)
        if op.lower() == "after":
            first, second = second, first
        target = int(op.lower() != "before")
    if not first or not second:
        return None
    return Sequence(resolve_location(first, second), resolve_location(second, first), target)


@dataclass(frozen=True)
class Event:
    video_id: str
    start_s: float
    end_s: float
    time_s: float
    score: float
    mean_2s: float
    accepted: bool


def candidates(scores, videos, times, policy):
    """Use the center of a locally dominant run, away from transitions."""
    median = float(np.median(scores))
    floor = (median + float(scores.max())) / 2
    events = []
    for video in np.unique(videos):
        rows = np.flatnonzero(videos == video)
        values, ids, offsets = scores[rows], videos[rows], times[rows]
        # Suppress scene-level background and retain repeated excursions.
        cutoff = max(floor, (float(np.median(values)) + float(values.max())) / 2)
        active = values >= cutoff
        edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
        for start, stop in edges.reshape(-1, 2):
            peak = start + values[start:stop].argmax()
            nearby = np.abs(offsets - offsets[peak]) <= 2.0 + 1e-9
            if values[peak] < values[nearby].max():
                continue
            # With two central samples, prefer the stronger one.
            left, right = (start + stop - 1) // 2, (start + stop) // 2
            local = right if values[right] > values[left] else left
            score = float(values[local])
            mean = temporal_mean(values, ids, offsets, local)
            events.append(Event(
                str(video), float(times[rows[start]]), float(times[rows[stop - 1]]),
                float(offsets[local]), score, mean, policy.accepts(score, score - median, mean),
            ))
    return events


def gap(a, b):
    return b.start_s - a.end_s if a.video_id == b.video_id else None


def ordered_pair(first, second):
    """Maximize the weaker event score, then minimize the time between runs."""
    by_video = {}
    for event in second:
        if event.accepted:
            by_video.setdefault(event.video_id, []).append(event)
    best = None
    for a in first:
        if not a.accepted:
            continue
        for b in by_video.get(a.video_id, ()):
            if a.end_s > b.start_s or a.time_s >= b.time_s:
                continue
            key = (min(a.score, b.score), -gap(a, b))
            if best is None or key > best[0]:
                best = key, (a, b)
    return best[1] if best else None


def sequence_answer(query_id, sequence, timelines, videos, times, policy):
    groups = [candidates(scores, videos, times, policy) for scores in timelines]
    pair = ordered_pair(*groups)
    result = {"id": query_id, "status": "NOT_FOUND"}
    if pair:
        target = pair[sequence.target]
        result.update(status="FOUND", video_id=target.video_id, time_s=round(target.time_s, 3),
                      score=round(min(event.score for event in pair), 6))
    # If ordering fails, show independent candidates for diagnosis only.
    evidence = pair or tuple(max(group, key=lambda e: e.score) for group in groups)
    detail = {
        **result,
        "target_event": sequence.target + 1,
        "ordered_pair": pair is not None,
        "events": [{"text": text, **asdict(event)} for text, event in
                   zip((sequence.first, sequence.second), evidence)],
        "gap_s": gap(*evidence),
    }
    return result, detail
