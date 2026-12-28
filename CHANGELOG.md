# Changelog

## Stage 4

- Added two-event search for before, after, leading after and then. Select non-overlapping same-video runs and return the requested event with both events in optional diagnostics.
- Added a bounded text embedding cache, opt-out and single-prompt flags, separate decode and embedding timers, repeated-query benchmarks, reverse probes and synthetic tests.
- Archived the Stage 3 submission. Saved the 24-query baseline, manual checks, evidence, measurements and final answers. Condensed the README and retained earlier reports in EARLIER_STAGES.md.

## Stage 3 follow-up

- Replaced the false-accept cap with balanced leave-one-out comparisons for 19 rules. Added per-query diagnostics, decisions and fold thresholds from three cached indexes.
- Made `mean-2s` the default, accepting a same-video window mean of at least 0.18428603890869352. Added margin-only and OR options, preserving letterbox ranking and the answer schema.
- Updated root answers. The held-out rule produced 3/4 false accepts, 1/16 false rejects and 7/20 successes. The final fit produced 3/4, 0/16 and 8/20 respectively.

## Stage 3

- Added score and median-margin rejection after the unchanged letterbox ranking.
- Added the `NOT_FOUND` response, raw candidate diagnostics, and threshold boundary tests.
- Saved the frozen 20-query baseline, manual labels, held-out comparison, full-fit thresholds, and updated root answers.

## Stage 2

- Evaluated max and mean fusion from cached center and letterbox embeddings and recorded their frame reviews and costs.
- Made letterbox the default and updated the root answer file to the combined Stage 2 queries. Archived the Stage 1 answers.
- Added letterboxed full frames and overlapping tiles with max-over-views scoring.
- Added optional winning-view evidence and contact-sheet overlays while preserving the evaluator JSON interface and loading legacy indexes.
- Added packet preparation, geometry and scoring tests, and the frozen-baseline comparison on the combined packet corpus.

## Stage 1

- Added timestamped CPU CLIP frame indexing, persisted features, and collection-wide search.
- Added the assessment JSON interface, ranked single-query CLI, and local contact-sheet rendering.
