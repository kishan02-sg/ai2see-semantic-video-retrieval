"""Fit each rejection family independently, leaving one query out at a time."""
import argparse
import json
import math
from itertools import product
from pathlib import Path

from main import write_json
from rejection import RUNTIME_RULES, THRESHOLD_KEYS


FEATURES = (
    "mean_1s", "count_1s", "count_2s",
    "gap_p95", "gap_p99", "gap_far", "video_pairs", "near_pairs",
    "correlation", "object", "attribute", "action", "minimum",
)
RULES = {**RUNTIME_RULES, **{key: (key,) for key in FEATURES}}


def candidate_thresholds(values):
    ordered = sorted(set(values))
    # Include pass-all and reject-all training decisions. All features are >= -1.
    return [-1.0, *((a + b) / 2 for a, b in zip(ordered, ordered[1:])),
            math.nextafter(ordered[-1], math.inf)]


def accepts(row, name, thresholds):
    combine = any if name == "score-or-margin" else all
    return combine(row[key] >= value for key, value in thresholds.items())


def tune(rows, name):
    positives = sum(row["present"] for row in rows)
    negatives = len(rows) - positives
    keys = RULES[name]
    grids = [candidate_thresholds([row[key] for row in rows]) for key in keys]

    def objective(values):
        thresholds = dict(zip(keys, values))
        fa = fr = hits = 0
        for row in rows:
            found = accepts(row, name, thresholds)
            if row["present"]:
                fr += not found
                hits += found and row["candidate_correct"]
            else:
                fa += found
        # Exact integer comparison of (FNR + FPR), then maximize correct answers.
        return (fr * negatives + fa * positives, -(hits + negatives - fa), fr, values)

    return dict(zip(keys, min(product(*grids), key=objective)))


def outcome(row, name, thresholds):
    found = accepts(row, name, thresholds)
    correct = row["present"] and row["candidate_correct"] if found else not row["present"]
    result = {
        "id": row["id"], "status": "FOUND" if found else "NOT_FOUND",
        "correct": correct,
    }
    if found:
        result.update(video_id=row["video_id"], time_s=row["time_s"])
    return result


def summarize(rows, outcomes):
    positives = sum(row["present"] for row in rows)
    negatives = len(rows) - positives
    fa = fr = 0
    for row, result in zip(rows, outcomes, strict=True):
        if row["present"]:
            fr += result["status"] == "NOT_FOUND"
        else:
            fa += result["status"] == "FOUND"
    return {
        "false_accept": {"count": fa, "total": negatives},
        "false_reject": {"count": fr, "total": positives},
        "balanced_accuracy": 1 - (fa / negatives + fr / positives) / 2,
        "end_to_end": {"count": sum(row["correct"] for row in outcomes), "total": len(rows)},
    }


def evaluate(rows):
    if min(sum(row["present"] is label for row in rows) for label in (True, False)) < 2:
        raise ValueError("Leave-one-out requires at least two positives and two negatives")
    rules = {}
    for name in RULES:
        held_out = []
        for i, row in enumerate(rows):
            thresholds = tune(rows[:i] + rows[i + 1:], name)
            held_out.append({**outcome(row, name, thresholds), "thresholds": thresholds})
        fit = tune(rows, name)
        final = [outcome(row, name, fit) for row in rows]
        rules[name] = {
            "leave_one_out": {"counts": summarize(rows, held_out), "queries": held_out},
            "all_labels_fit": {"thresholds": fit, "counts": summarize(rows, final), "queries": final},
        }
    return rules


def read_rows(features, labels, evidence):
    def by_id(path):
        records = json.loads(path.read_text(encoding="utf-8-sig"))
        lookup = {row["id"]: row for row in records}
        if len(lookup) != len(records):
            raise ValueError(f"Duplicate IDs in {path}")
        return lookup

    signals, judgments, candidates = map(by_id, (features, labels, evidence))
    if not signals.keys() == judgments.keys() == candidates.keys():
        raise ValueError("Mismatched query IDs")
    rows = []
    for qid, row in signals.items():
        candidate = candidates[qid]
        if any(row[key] != candidate[key] for key in ("video_id", "time_s", "s_top", "margin")):
            raise ValueError(f"Candidate changed for {qid}, verify evidence and re-grade before evaluating")
        if any(type(judgments[qid][key]) is not bool for key in ("present", "candidate_correct")):
            raise ValueError(f"Missing manual grade for {qid}")
        rows.append({**row, **judgments[qid]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("features", "labels", "evidence", "report", "thresholds-out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    rows = read_rows(args.features, args.labels, args.evidence)
    rules = evaluate(rows)
    write_json(args.report, {"rules": rules})
    settings = {}
    for name, rule in rules.items():
        thresholds = rule["all_labels_fit"]["thresholds"]
        if name in RUNTIME_RULES:
            settings[name] = {THRESHOLD_KEYS[key]: value for key, value in thresholds.items()}
        print(name, end=" ")
        for split in ("leave_one_out", "all_labels_fit"):
            counts = rule[split]["counts"]
            print(counts["balanced_accuracy"], *(counts[key]["count"] for key in
                  ("false_accept", "false_reject", "end_to_end")), end=" | ")
        print(thresholds)
    write_json(args.thresholds_out, settings)


if __name__ == "__main__":
    main()
