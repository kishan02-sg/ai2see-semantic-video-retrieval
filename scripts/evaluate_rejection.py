import argparse
import json
import math
from dataclasses import asdict
from itertools import product
from pathlib import Path

from main import write_json
from rejection import RULE_NAMES, RejectionPolicy


def candidate_thresholds(values, lower_bound):
    return sorted({lower_bound, *values, math.nextafter(max(values), math.inf)})


def tune(rows, name):
    if name == "always":
        return RejectionPolicy()
    positives = [row for row in rows if row["present"] is True]
    negatives = [row for row in rows if row["present"] is False]
    labelled = positives + negatives
    scores = candidate_thresholds([row["s_top"] for row in labelled], -1.0)
    margins = (
        candidate_thresholds([row["margin"] for row in labelled], 0.0)
        if name == "score-margin" else [None]
    )
    feasible = []
    for score, margin in product(scores, margins):
        policy = RejectionPolicy(score, margin)
        false_accepts = sum(policy.accepts(row["s_top"], row["margin"]) for row in negatives)
        if 5 * false_accepts > len(negatives):
            continue
        false_rejects = sum(not policy.accepts(row["s_top"], row["margin"]) for row in positives)
        key = (false_rejects, false_accepts, -score, -(margin or 0.0))
        feasible.append((key, policy))
    return min(feasible, key=lambda entry: entry[0])[1]


def outcome(row, policy):
    answer = policy.answer(row["id"], row)
    accepted = answer["status"] == "FOUND"
    correct = None
    if row["present"] is not None:
        correct = (row["present"] and row["candidate_correct"]) if accepted else not row["present"]
    return {
        **answer,
        "present": row["present"],
        "s_top": row["s_top"],
        "margin": row["margin"],
        "correct": correct,
    }


def summarize(outcomes):
    negatives = [row for row in outcomes if row["present"] is False]
    positives = [row for row in outcomes if row["present"] is True]
    return {
        "false_accept": {"count": sum(row["status"] == "FOUND" for row in negatives), "total": len(negatives)},
        "false_reject": {"count": sum(row["status"] == "NOT_FOUND" for row in positives), "total": len(positives)},
        "end_to_end": {"count": sum(row["correct"] is True for row in outcomes), "total": len(positives) + len(negatives)},
    }


def evaluate(rows):
    labelled = [row for row in rows if row["present"] is not None]
    if sum(row["present"] is True for row in labelled) < 2 or sum(row["present"] is False for row in labelled) < 2:
        raise ValueError("Leave-one-out requires at least two positive and two negative labels")

    rules = {}
    settings = {}
    for name in RULE_NAMES:
        final_policy = tune(labelled, name)
        settings[name] = asdict(final_policy)
        held_out, final_fit = [], []
        for row in rows:
            training = [other for other in labelled if other["id"] != row["id"]]
            fold_policy = tune(training, name)
            held_out.append({**outcome(row, fold_policy), "thresholds": asdict(fold_policy)})
            final_fit.append(outcome(row, final_policy))
        rules[name] = {
            "leave_one_out": {"counts": summarize(held_out), "queries": held_out},
            "all_labels_fit": {"counts": summarize(final_fit), "queries": final_fit},
        }
    return settings, rules


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description="Calibrate and evaluate rejection from cached candidate evidence")
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--thresholds-out", type=Path, required=True)
    args = parser.parse_args()

    candidates = read_json(args.evidence)
    label_rows = read_json(args.labels)
    labels = {entry["id"]: entry for entry in label_rows}
    candidate_ids = {row["id"] for row in candidates}
    if len(labels) != len(label_rows) or len(candidate_ids) != len(candidates) or candidate_ids != labels.keys():
        parser.error("evidence and labels must contain the same unique query IDs")
    rows = [{**row, **labels[row["id"]]} for row in candidates]
    settings, rules = evaluate(rows)
    write_json(args.thresholds_out, settings)
    write_json(args.report, {"rules": rules})
    summary = {
        name: {
            "thresholds": settings[name],
            "leave_one_out": rule["leave_one_out"]["counts"],
            "all_labels_fit": rule["all_labels_fit"]["counts"],
        }
        for name, rule in rules.items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
