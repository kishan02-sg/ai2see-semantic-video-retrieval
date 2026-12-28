# AI2SEE semantic video retrieval

The CLI searches a folder of MP4s with natural language. The CPU index uses letterboxed full frames by default. Stage 3 ranks the frames, then checks the mean cosine around the highest-scoring candidate.

## Setup

Use Python 3.12 on Windows or x86-64 Linux. Run the commands below from the repository root in PowerShell.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m zipfile -e ../AI2SEE_Stage_1.zip data
```

On Linux, create and activate the environment with `python3.12 -m venv .venv` and `source .venv/bin/activate`. Adjust the archive path to its location. The first model load downloads weights from Hugging Face to `.model-cache/`. After that download, set `HF_HUB_OFFLINE=1` to run using the local cache.

## Run

The evaluator can use its own paths and filenames. `search` accepts a JSON array of `{id, text}` objects and writes one record per query in input order. A `FOUND` record contains `id`, `status`, `video_id`, `time_s`, and `score`. A `NOT_FOUND` record contains only `id` and `status`. The video ID is the MP4 filename stem. The root answer file contains all 20 Stage 3 results. The 13 Stage 2 answers remain in the letterbox archive. [Current answers](answers.json), [Stage 2 archive](results/stage2/letterbox.json)

```shell
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

These commands reproduce the Stage 1 center-crop run with the extracted packet and generate the contact sheet locally.

```shell
python main.py index --videos data/videos --out data/stage1-reproduction/index --view-strategy center
python main.py search --index data/stage1-reproduction/index --queries data/queries.json --out data/stage1-reproduction/answers.json --benchmark-repeats 5 --rejection always
python main.py contact-sheet --videos data/videos --answers data/stage1-reproduction/answers.json
```

The sheet at `data/contact-sheet.png` labels each winning frame with the query ID, video ID, timestamp, and score. It contains source imagery and stays local. The original Stage 1 answers are archived separately. [Stage 1 answers](results/stage1/answers.json)

The `query` command prints raw ranked alternatives across the archive for inspection.

```shell
python main.py query --index index --text "a person on a bicycle" --top-k 5
```

## Design

- **Sampling.** PyAV decodes in display order. The first available frame at or after each 0.5-second sampling point is selected once. Each index row stores the frame's actual presentation timestamp relative to the MP4 start. The half-second interval gives a short action more sampling opportunities than a one-second interval. Use `--sample-interval 1` to reduce CPU embedding work.
- **Encoder.** Use `openai/clip-vit-base-patch32` at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, with the repository's `pytorch_model.bin` weights and matching image processor and tokenizer. Inference uses FP32 on CPU, up to four PyTorch intra-op threads, and batches of eight images by default. [Model card](https://huggingface.co/openai/clip-vit-base-patch32)
- **Index and ranking.** `index/frames.npz` stores normalized frame embeddings, video IDs, timestamps, and model settings. A new search process loads that cache and embeds the query text. The ranking score is raw cosine similarity between normalized text and frame vectors. Higher scores rank first, with index order breaking ties. The rejection rule checks the top candidate after ranking.

## Stage 1 measurements

Measured offline on Windows with an Intel Core i5-1235U, CPU PyTorch 2.9.1, four intra-op threads, and the default 0.5-second sample interval and batch size of eight.

| Measurement | Observed |
| --- | ---: |
| Videos | 2 |
| Image frames embedded | 240 (120 per clip) |
| On-disk index | 497,388 bytes |
| Indexing wall time | 89.820 s |
| CLIP load from local cache, measured separately | 0.798 s |
| Median warm query latency | 48.004 ms |

Indexing includes video decode, preprocessing, image inference, and writing the finished index. Warm latency covers text inference, scoring all frames, and selecting the winner in a separate search process. It covers 25 calls (five queries repeated five times) after one unmeasured warm-up. Model download, model and index loading, and JSON output are outside the warm measurement.

| Query | Video | Time (s) | Cosine score | Manual frame check |
| --- | --- | ---: | ---: | --- |
| Q01 | V1 | 47.000 | 0.288750 | Indoor waiting area with rows of benches |
| Q02 | V2 | 18.500 | 0.294341 | Large white bus in the parking-lot foreground |
| Q03 | V2 | 35.500 | 0.292628 | Cyclist among parked cars |
| Q04 | V1 | 8.500 | 0.268728 | Person seated on the pink bench near a window |
| Q05 | V2 | 19.000 | 0.222010 | Miss. The bus is still in view. |

Q05 asks for a pedestrian after the bus and bicycle have left. The result suggests that the single-frame score gives weight to the named objects even when the query asks for their prior departure. As a check, removing just the `after` clause moved the top result from 19.0 s to 56.5 s in V2 using the same index. A further test would annotate the bus exit, bicycle exit, and leftward pedestrian intervals, then check whether requiring the candidate frame to fall after both exits recovers the requested moment.

## Stage 2 · Small objects and interactions

Stage 2 searches the combined clips from both packets for the combined query list. The `index` command accepts `--view-strategy` to choose the representation. Use `--rejection always` to reproduce these earlier results.

| Variant | Strategy | Views per frame |
| --- | --- | ---: |
| A | `center` uses the pretrained CLIP processor's center crop | 1 |
| B | `letterbox` preserves the whole frame at its original aspect ratio | 1 |
| C | `tiles` adds a 2×2 grid to the letterboxed frame. Adjacent tiles overlap by about 20% of their width or height. | 5 |

B and C letterbox each view to CLIP's input size using padding near the model's RGB means. Each frame gets the maximum cosine score across its views. Each query returns the strongest frame in the collection. Tile context can help small objects while a local match can also outrank a frame that better captures the requested relationship.

Use the commands below to reproduce the comparison. Substitute `center`, `letterbox`, or `tiles` for `STRATEGY` in both the flag and paths. The comparison used the actual frozen Stage 1 commit `596bc84b2604fa6dc010a28bae39f064c654169c` for A, before changing the code. The current code can query that index and rebuild the center-crop baseline.

```shell
python scripts/prepare_stage2.py ../AI2SEE_Stage_1.zip ../AI2SEE_Stage_2.zip
python main.py index --videos data/stage2/videos --out data/stage2/STRATEGY/index --view-strategy STRATEGY
python main.py search --index data/stage2/STRATEGY/index --queries data/stage2/queries.json --out data/stage2/STRATEGY/answers.json --details-out data/stage2/STRATEGY/evidence.json --benchmark-repeats 5 --rejection always
python main.py contact-sheet --videos data/stage2/videos --answers data/stage2/STRATEGY/evidence.json --out data/stage2/STRATEGY/contact-sheet.png
python -m unittest discover -s tests -v
```

The optional evidence JSON adds the winning view name and box as `[left, top, right, bottom]` in source pixels, with exclusive right and bottom edges. Legacy indexes can provide the center view name and use `null` for the box. The contact sheet overlays stored boxes on the source frames and stays local.

### CPU measurements

All variants used the same four clips, 13 questions, half-second sample grid, batch size of eight, and pinned CLIP weights. Each index used the same 480 source timestamps. The runs used the Intel Core i5-1235U and four PyTorch intra-op threads. Indexing time covers decode, view preparation, embedding, and writing the index. Warm query latency is the median of 65 calls per variant after one warm-up, with text encoding and frame ranking included. A uses the v1 index format. B and C also store the view boxes.

| Variant | Embedded views | Indexing wall time (s) | Index bytes | Median warm query (ms) |
| --- | ---: | ---: | ---: | ---: |
| A | 480 | 75.477 | 992,836 | 24.853 |
| B | 480 | 83.880 | 1,000,974 | 28.172 |
| C | 2,400 | 304.133 | 4,964,062 | 29.105 |

The run records and winning boxes are available as text. [Benchmark records](results/stage2/benchmarks.json), [winning views](results/stage2/winning-views.json)

### Manual evidence review

Each result lists `video / seconds / cosine`. I checked the original frame, with nearby frames used to verify motion. I graded **match**, **partial** when some required evidence was visible, and **miss**. A partial is outside the confirmed match count. These are observations on the supplied questions.

| Query | A | B | C | Frame check |
| --- | --- | --- | --- | --- |
| Q01 | V1 / 47 / 0.288750 | V4 / 49 / 0.283892 | V1 / 37 / 0.297023 | A/C match. B selects the locker hallway. |
| Q02 | V2 / 18.5 / 0.294341 | V2 / 17.5 / 0.320535 | V2 / 20.5 / 0.321200 | All show the white bus in the foreground. |
| Q03 | V2 / 35.5 / 0.292628 | V2 / 30.5 / 0.283474 | V2 / 32 / 0.320582 | All show the cyclist among the parked cars. |
| Q04 | V1 / 8.5 / 0.268728 | V1 / 27 / 0.252546 | V1 / 21.5 / 0.289827 | All show a person seated on the pink bench near the window. |
| Q05 | V2 / 19 / 0.222010 | V2 / 17.5 / 0.238538 | V2 / 56.5 / 0.239769 | A/B show the bus in the foreground. C is partial. The pedestrian is going left and a bus remains visible on the far road. |
| Q06 | V1 / 39.5 / 0.226140 | V1 / 3.5 / 0.190681 | V1 / 38.5 / 0.258887 | All source frames show the camo backpack on the black bench. A clips part of it. |
| Q07 | V2 / 55 / 0.239499 | V2 / 30 / 0.230535 | V2 / 26.5 / 0.250672 | All source frames show the hydrant. A's center crop and C's winning top-right tile exclude it. |
| Q08 | V4 / 11.5 / 0.258569 | V3 / 55.5 / 0.254112 | V4 / 56.5 / 0.293150 | B shows silver dispensers by the gym bleachers. A/C select the hallway table. |
| Q09 | V4 / 21 / 0.288671 | V4 / 4.5 / 0.265715 | V4 / 56.5 / 0.313130 | All show the orange packets on the table by the lockers. |
| Q10 | V3 / 0 / 0.308373 | V3 / 40.5 / 0.319240 | V3 / 29 / 0.345071 | A is partial. The person in red is left of the entire chair block and walking. B/C put the person within the chair block's horizontal span. |
| Q11 | V1 / 4 / 0.279192 | V1 / 1.5 / 0.247220 | V1 / 57.5 / 0.287221 | All miss the specified person bending over a bag on the floor. |
| Q12 | V3 / 8 / 0.282124 | V3 / 54.5 / 0.294654 | V3 / 54.5 / 0.310310 | A shows no reach at the table. B/C are partial. The person is at the drinks table with the arm drawn back. The extension is visible at 54.0 s. |
| Q13 | V4 / 58 / 0.294307 | V4 / 43.5 / 0.283129 | V4 / 59 / 0.309524 | In all three, the blue-shirted person is already upright. |

| Variant | Confirmed matches | Improved / worsened / unchanged vs. A |
| --- | ---: | --- |
| A | 7 | Reference |
| B | 7 | 2 / 2 / 9 |
| C | 7 | 2 / 1 / 10 |

Changes use the three manual grades, ordered match, partial, miss. Under a confirmed-match-only comparison, B gains Q08 and loses Q01. C preserves the same set of confirmed matches as A. The exact output files retain the evaluator's schema. [A answers](results/stage2/center.json), [B answers](results/stage2/letterbox.json), [C answers](results/stage2/tiles.json)

### Failure diagnosis

- **Q05, wrong temporal condition.** A scores a frame with the bus still in the foreground. C finds the requested walking direction but places the pedestrian at a time with a visible bus on the far road.
- **Q08, small object with context near the crop boundary.** A picks the hallway table. In the original gym frame at V3 0 s, the dispensers are close to the center-crop boundary, which cuts out nearby bleacher context and part of the table. The pre-edit prediction was that the bottom-left tile could recover this evidence. B selects the correct gym table. C scores a bottom-right tile of the hallway table highest, the same frame and tile that wins for Q09. The higher cosine reflects a stronger local match to the wrong scene.
- **Q10, wrong action or relation.** Adjacent frames show that A's red-shirted person is walking. B/C select a time when the person's horizontal position overlaps the chair block.
- **Q11, wrong subject and interaction.** A selects an upright person walking through the waiting area. The specified clothing, hair and bending-over-a-bag relation are absent from that match.
- **Q12, wrong interaction timestamp.** A finds the gym with the blue-shirted person away from the drinks table. B/C move close to the action. The frame with the arm extended is on the sampling grid, so the remaining miss is in ranking the moment.
- **Q13, wrong action phase.** A finds the correct snack table with the blue-shirted person already standing. The same issue persists for B/C.

Tiling adds partial evidence for Q05 and Q12 and yields zero additional confirmed matches on these questions. It costs about four times the indexing time and five times the index bytes of A. Its maximum also raises the score of the Q08 hallway distractor, which matters when setting rejection thresholds. Spatial relations and the exact phase of short actions remain weak under single-frame cosine ranking.

### Cached fusion follow-up and shipped default

D takes the maximum of the center and letterbox cosine scores for each frame. E takes their arithmetic mean. I checked that the cached indexes agreed on the source timestamps and reused their embeddings. Both ranked the same 480 frames for the same 13 questions. The table gives `video / seconds / score` and the grade from the local contact-sheet and neighboring-frame review.

| Query | D · Max | E · Mean | Frame check |
| --- | --- | --- | --- |
| Q01 | V1 / 47 / 0.288750 | V4 / 56 / 0.275988 | D match. E picks the locker hallway. |
| Q02 | V2 / 17.5 / 0.320535 | V2 / 19 / 0.305183 | Both match the white bus in the foreground. |
| Q03 | V2 / 35.5 / 0.292628 | V2 / 35.5 / 0.279189 | Both match the cyclist among parked cars. |
| Q04 | V1 / 8.5 / 0.268728 | V1 / 8.5 / 0.258725 | Both match the person seated on the pink bench. |
| Q05 | V2 / 17.5 / 0.238538 | V2 / 19 / 0.226922 | Both miss. The bus is still in the foreground. |
| Q06 | V1 / 39.5 / 0.226140 | V1 / 8.5 / 0.204294 | Both source frames show the camo backpack on the bench. |
| Q07 | V2 / 55 / 0.239499 | V2 / 48.5 / 0.232234 | Both source frames show the hydrant. |
| Q08 | V4 / 11.5 / 0.258569 | V3 / 54.5 / 0.249630 | E finds the gym dispensers. D picks the hallway table. |
| Q09 | V4 / 21 / 0.288671 | V4 / 4.5 / 0.274075 | Both match the orange packets by the lockers. |
| Q10 | V3 / 40.5 / 0.319240 | V3 / 38.5 / 0.311739 | Both miss. The red-shirted person overlaps the chair block's horizontal span. |
| Q11 | V1 / 4 / 0.279192 | V1 / 4 / 0.260466 | Both miss the requested person bending over a bag. |
| Q12 | V3 / 54.5 / 0.294654 | V3 / 35 / 0.285124 | D is partial and lands just after the reach. E shows the blue-shirted person away from the table. |
| Q13 | V4 / 58 / 0.294307 | V4 / 43.5 / 0.284883 | Both miss. The blue-shirted person is already upright. |

| Variant | Confirmed / partial / miss | Improved / worsened / unchanged vs. A |
| --- | --- | --- |
| A | 7 / 1 / 5 | Reference |
| D | 7 / 1 / 5 | 1 / 1 / 11 |
| E | 7 / 0 / 6 | 1 / 2 / 10 |

Both fusions require two embedded views per frame, or 960 on this corpus. A fresh build is estimated at 159.357 s by summing the measured A and B indexing times. That estimate includes two passes through the footage. The packed cache measured 1,991,798 bytes. Prototype warm medians were 20.333 ms for D and 20.908 ms for E over 65 calls each after warm-up. These timings include text encoding and ranking. [D answers](results/stage2/fusion-max.json), [E answers](results/stage2/fusion-mean.json), [fusion timing records](results/stage2/fusion-metrics.json)

**`letterbox` ships as the default.** D traded the Q10 partial for Q12. E gained Q08, lost Q01, and lost the Q10 partial. Letterbox preserves the edge evidence involved in Q06, Q07, and Q08, and it keeps a single view per frame. It has seven confirmed matches, recovers Q08, and regresses Q01 on this set. `center` remains available to reproduce Stage 1.

Recompute D and E with the existing Stage 2 center and letterbox caches. Substitute the paths to your cached indexes if they differ.

```shell
python -m scripts.evaluate_fusions --center data/stage2/center/index --letterbox data/stage2/letterbox/index --queries data/stage2/queries.json --out data/stage2/fusion-review
python main.py contact-sheet --videos data/stage2/videos --answers data/stage2/fusion-review/fusion-max.json --out data/stage2/fusion-review/max-contact-sheet.png
python main.py contact-sheet --videos data/stage2/videos --answers data/stage2/fusion-review/fusion-mean.json --out data/stage2/fusion-review/mean-contact-sheet.png
```

## Stage 3 · Negative queries and rejection

The Stage 3 packet adds seven questions to the earlier 13 and uses the same four clips. It provides the answer schema and no labels or split. I saved the frozen Stage 2 letterbox run on all 20 queries before changing the code. The Stage 3 always-return option reproduced every frozen answer. [Frozen baseline](results/stage3/baseline.json)

### Balanced calibration and default

**The default `mean-2s` accepts a frame when the mean cosine within ±2 seconds of the letterbox winner in the same video is at least 0.18428603890869352.** It uses the original winner's timestamp and cosine in the answer. It needs one index and one text encoding. The old false-accept cap forced zero training false accepts with so few negatives and discarded most present requests. The new default has no separate score or margin cutoff.

I reused the [manual review](results/stage3/labels.json) of the clips and neighboring frames. Presence means matching evidence exists somewhere in the archive. Returning a present event at the wrong moment fails the end-to-end check. This includes the partial reach in Q12. Q14, Q16, Q18 and Q20 were judged absent. The [frozen candidates](results/stage3/candidates.json) preserve the original top frames and raw scores.

- **Objective.** Balanced presence accuracy is the average of the fraction of present queries accepted and the fraction of absent queries rejected. Each training fit maximizes this value, then end-to-end successes, then prefers fewer false rejections. Remaining ties use the lower threshold tuple in feature order. End-to-end success counts correct accepted frames plus correct rejections.
- **Leave-one-out (LOO).** For each rule, fit on 19 queries and predict the excluded one. Threshold candidates are midpoints between distinct training values, a permissive lower bound of −1 and the next float above the training maximum. Two-input rules search both grids jointly. All comparisons use unrounded values and inclusive lower bounds. The table pools the 20 predictions before computing class fractions.
- **Selection.** I required at least 12 of 16 present queries retained in both LOO and the final fit, and preferred the simplest rule beating always-return on balanced presence accuracy. Among rules that use the existing letterbox scores alone, the two temporal means tied. I picked ±2 s because the closest present and absent examples around the full-fit cutoff have a wider gap there. This choice uses the observed sample. The rule comparison shares the same 20 labels, so the selected result has no independent test set.
- **Final fit.** Refit each family on all 20 labels. The [root answers](answers.json) use this in-sample fit. [Runtime thresholds](rejection_thresholds.json), [all fold thresholds, decisions and final fits](results/stage3/evaluation.json), [submission diagnostics](results/stage3/submission.json)

### Held-out feature comparison

The trial reused the three Stage 2 image caches with matching video IDs and timestamps. All rules gate the same letterbox winner. FA counts accepted absent queries and FR counts rejected present queries.

| Rule | Balanced presence | FA | FR | End-to-end |
| --- | ---: | ---: | ---: | ---: |
| Always return | 50.0% | 4/4 | 0/16 | 7/20 |
| Top cosine | 21.875% | 3/4 | 13/16 | 2/20 |
| Median margin | 43.75% | 1/4 | 14/16 | 5/20 |
| Score AND margin | 15.625% | 3/4 | 15/16 | 2/20 |
| Score OR margin | 46.875% | 1/4 | 13/16 | 5/20 |
| **Mean within ±2 s** | 59.375% | 3/4 | 1/16 | 7/20 |
| Mean within ±1 s | 59.375% | 3/4 | 1/16 | 7/20 |
| Near-peak count, ±1 s | 46.875% | 4/4 | 1/16 | 6/20 |
| Near-peak count, ±2 s | 46.875% | 4/4 | 1/16 | 6/20 |
| Gap to P95 | 40.625% | 1/4 | 15/16 | 4/20 |
| Gap to P99 | 53.125% | 0/4 | 15/16 | 5/20 |
| Gap to distant best | 40.625% | 1/4 | 15/16 | 4/20 |
| Same-video pairs | 62.5% | 2/4 | 4/16 | 8/20 |
| Same video and nearby pairs | 56.25% | 1/4 | 10/16 | 6/20 |
| Mean pairwise correlation | 56.25% | 2/4 | 6/16 | 7/20 |
| Object | 56.25% | 3/4 | 2/16 | 7/20 |
| Attribute | 25.0% | 4/4 | 8/16 | 4/20 |
| Action or relation | 59.375% | 3/4 | 1/16 | 7/20 |
| Minimum of three parts | 53.125% | 2/4 | 7/16 | 6/20 |

- **Score and margin.** Score is the best frame cosine. Margin subtracts the median of all frame scores from that peak. Both are ranking statistics. AND requires both cutoffs and OR requires either. The full-fit score-only cutoff is 0.2174062356352806 and the margin-only cutoff is 0.10541244596242905. AND reduces to score-only with a permissive margin of −1. OR uses 0.29328426718711853 and 0.10541244596242905. The fitted cutoffs were unstable across folds. Score-only rejected 13 present requests in LOO and just one in the full fit.
- **Temporal support.** Window means include the peak and only available samples of that video. Counts exclude the peak and include other samples no more than 0.02 below it.
- **Distinctiveness.** Subtract the archive's 95th or 99th percentile from the peak, or subtract the strongest frame in another video or at least five seconds away in the same one.
- **Cross-view agreement.** Count pairs among center, letterbox and tiles whose winners share a video, then separately count pairs also within two seconds. Correlation averages the three pairwise Pearson coefficients across aligned frame scores. Tiles use the per-frame maximum. Same-video agreement led the table and required unanimous video IDs. It rejected Q14 and Q20 but also Q01, Q08, Q15 and Q17, including a correct Q08 frame. Running it would require the two additional indexes and their image embedding work.
- **Query parts.** A fixed English pattern extracts the subject head, modified noun or appearance phrase, and action or relation. Each phrase is scored at the original top frame. The minimum requires evidence for all three. Extraction sees only text. It can repeat a noun or mistake a location for clothing, as with the hallway in Q18. The [feature records](results/stage3/features.json) include the phrases, individual sub-scores and three view winners.

### Submitted answers and limitations

| Evaluation | Balanced presence | FA | FR | End-to-end |
| --- | ---: | ---: | ---: | ---: |
| Always return | 50% | 4/4 | 0/16 | 7/20 |
| Mean ±2 s, LOO | 59.375% | 3/4 | 1/16 | 7/20 |
| Mean ±2 s, all labels fit | 62.5% | 3/4 | 0/16 | 8/20 |

**No feature separated the classes cleanly.** Top cosine ranges overlap (present 0.190681–0.320535, absent 0.206537–0.291915). The absent gym cyclist, yellow bus and helmet requests still have high two-second means. Q20's 0.182935 falls just below Q06's 0.185637. Holding out Q06 moves the cutoff to 0.202632, losing a correct backpack frame. Consequently LOO trades one genuine retrieval for one correct rejection. The extra full-fit success depends on that narrow boundary. With four negatives, one decision changes the false-accept fraction by one quarter.

The submitted rule rejects only Q20. It accepts absent Q14, Q16 and Q18. It retains the original incorrect frames for present Q01, Q05, Q10–Q13, Q15, Q17 and Q19. Temporal averaging cannot check colors, relations or action order.

**Per-query decisions.** P means present and A means absent. F means FOUND at the listed frame and N means NOT_FOUND. A plus sign indicates end-to-end success. Score, margin, AND, OR and mean decisions are held out. The last column uses the full fit.

| ID | Label | Top | Margin | Mean ±2 s | Video / s | Always | Score | Margin gate | AND | OR | Mean | Submitted |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| Q01 | P | 0.283892 | 0.022095 | 0.279466 | V4 / 49 | F- | N- | N- | N- | N- | F- | F- |
| Q02 | P | 0.320535 | 0.146876 | 0.314094 | V2 / 17.5 | F+ | F+ | F+ | F+ | F+ | F+ | F+ |
| Q03 | P | 0.283474 | 0.132471 | 0.258668 | V2 / 30.5 | F+ | N- | F+ | N- | F+ | F+ | F+ |
| Q04 | P | 0.252546 | 0.016419 | 0.250353 | V1 / 27 | F+ | N- | N- | N- | N- | F+ | F+ |
| Q05 | P | 0.238538 | 0.078095 | 0.228883 | V2 / 17.5 | F- | N- | N- | N- | N- | F- | F- |
| Q06 | P | 0.190681 | 0.018925 | 0.185637 | V1 / 3.5 | F+ | N- | N- | N- | N- | N- | F+ |
| Q07 | P | 0.230535 | 0.111250 | 0.222328 | V2 / 30 | F+ | N- | N- | N- | N- | F+ | F+ |
| Q08 | P | 0.254112 | 0.035500 | 0.251070 | V3 / 55.5 | F+ | N- | N- | N- | N- | F+ | F+ |
| Q09 | P | 0.265715 | 0.073721 | 0.260360 | V4 / 4.5 | F+ | N- | N- | N- | N- | F+ | F+ |
| Q10 | P | 0.319240 | 0.061355 | 0.316231 | V3 / 40.5 | F- | F- | N- | N- | F- | F- | F- |
| Q11 | P | 0.247220 | 0.039279 | 0.233093 | V1 / 1.5 | F- | N- | N- | N- | N- | F- | F- |
| Q12 | P | 0.294654 | 0.060461 | 0.290684 | V3 / 54.5 | F- | F- | N- | N- | N- | F- | F- |
| Q13 | P | 0.283129 | 0.032823 | 0.278575 | V4 / 43.5 | F- | N- | N- | N- | N- | F- | F- |
| Q14 | A | 0.291538 | 0.060215 | 0.281352 | V3 / 50.5 | F- | F- | N+ | F- | N+ | F- | F- |
| Q15 | P | 0.263141 | 0.038680 | 0.260197 | V4 / 51 | F- | N- | N- | N- | N- | F- | F- |
| Q16 | A | 0.286814 | 0.099575 | 0.278980 | V2 / 15.5 | F- | F- | F- | F- | F- | F- | F- |
| Q17 | P | 0.228276 | 0.034452 | 0.223541 | V4 / 33.5 | F- | N- | N- | N- | N- | F- | F- |
| Q18 | A | 0.291915 | 0.081251 | 0.285069 | V4 / 43.5 | F- | F- | N+ | F- | N+ | F- | F- |
| Q19 | P | 0.239293 | 0.041008 | 0.230137 | V4 / 56 | F- | N- | N- | N- | N- | F- | F- |
| Q20 | A | 0.206537 | 0.023906 | 0.182935 | V2 / 30.5 | F- | N+ | N+ | N+ | N+ | N+ | N+ |

### Reproduce Stage 3

The normal CLI uses only the letterbox cache. Choose `--rejection always`, `score-only`, `margin-only`, `score-margin`, `score-or-margin` or `mean-2s`. The optional details file retains the top candidate and statistics for rejected requests. Keep contact sheets and caches local.

```shell
python scripts/prepare_stage3.py --previous-queries data/stage2/queries.json --packet ../AI2SEE_Stage_3.zip --out data/stage3/queries.json
python main.py search --index data/stage2/letterbox/index --queries data/stage3/queries.json --out data/stage3/answers.json --details-out data/stage3/submission.json
python main.py contact-sheet --videos data/stage2/videos --answers data/stage3/answers.json --out data/stage3/contact-sheet.png
python -m unittest discover -s tests -v
```

To reproduce the comparison from the saved statistics, run the second command below directly. To regenerate the statistics first, run the first command with the Stage 2 caches and supply its output as `--features` in the second command. The evaluator checks the raw scores, margins and winners against the reviewed candidates before reusing their grades. Load the resulting settings with `--thresholds data/stage3/thresholds.json`.

```shell
python -m scripts.rejection_features --center data/stage2/center/index --letterbox data/stage2/letterbox/index --tiles data/stage2/tiles/index --queries data/stage3/queries.json --out data/stage3/features.json
python -m scripts.evaluate_rejection --features results/stage3/features.json --labels results/stage3/labels.json --evidence results/stage3/candidates.json --report data/stage3/evaluation.json --thresholds-out data/stage3/thresholds.json
```

## Data credit

The supplied local footage comes from MEVA, the Multiview Extended Video with Activities dataset, by Kitware Inc. and IARPA. AI2SEE selected, trimmed, muted, and transcoded these excerpts for the assessment. See the packet's `CREDIT.txt` for source offsets and full attribution. [MEVA](https://mevadata.org/), [MEVA data license](https://mevadata.org/resources/MEVA-data-license.txt)
