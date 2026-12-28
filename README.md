# AI2SEE semantic video retrieval

The CLI searches a folder of MP4s with natural language. The CPU index uses letterboxed full frames by default. Stage 3 ranks the frames, then checks the highest-scoring candidate against the rejection thresholds.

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

### Rule and calibration

- **Rule.** Let `s_top` be the top frame's cosine and `margin` be `s_top` minus the median of all frame scores for that query. Accept the original top-ranked frame when `s_top >= T` and `margin >= M`. Score-only uses the `s_top >= T` condition. The gate uses unrounded values, and the optional evidence file retains the raw score, margin, and top candidate for both statuses.
- **Manual labels.** I reviewed the original footage and neighboring frames for actions. A positive has visible matching evidence somewhere in the four clips. A correct accepted answer also needs that evidence at its returned timestamp. Q14, Q16, Q18, and Q20 were labeled absent. Q12's Stage 2 partial counts as an incorrect timestamp in this exact-event evaluation. These are manual labels for this corpus. [Presence and top-frame judgments](results/stage3/labels.json)
- **Held-out estimate.** For each query, fit thresholds on the other 19 and score the held-out query once. Candidate thresholds are the distinct training values plus the permissive bound and a value immediately above the training maximum. Each fit minimizes false rejections subject to training false accepts at or below 20%. Ties favor fewer false accepts, then higher `T`, then higher `M`. Presence labels determine thresholds. Top-frame correctness is used to compute end-to-end success.
- **Submission fit.** Apply the same rule to all 20 labels after the held-out estimate. Score-only uses `T = 0.29465359449386597`. The submitted score-plus-margin rule uses that `T` and `M = 0.06046144664287567`. The root answer file uses this full-data fit. [Threshold settings](rejection_thresholds.json), [evaluation including fold thresholds](results/stage3/evaluation.json)

### Results

False accepts count accepted absent queries. False rejections count rejected present queries. End-to-end success counts correct accepted frames and correct rejections. A positive returned at the wrong frame is an end-to-end failure.

| Rule | Held-out false accepts | Held-out false rejections | Held-out end-to-end | Full-fit false accepts | Full-fit false rejections | Full-fit end-to-end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always return | 4/4 | 0/16 | 7/20 | 4/4 | 0/16 | 7/20 |
| Score only | 0/4 | 14/16 | 5/20 | 0/4 | 13/16 | 5/20 |
| Score + margin | 0/4 | 15/16 | 5/20 | 0/4 | 13/16 | 5/20 |

`P` means present and `N` means absent in the manual labels. In the decision columns, `F` is `FOUND`, `N` is `NOT_FOUND`, `+` is correct, and `−` is incorrect. Any `F` returns the top frame shown. The raw evidence and full-precision scores are saved separately. [Candidate evidence](results/stage3/candidates.json)

| Query | Label | `s_top` | Margin | Top video / s | Always | Score-only held out | Score+margin held out | Submitted |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| Q01 | P | 0.283892 | 0.022095 | V4 / 49 | F− | N− | N− | N− |
| Q02 | P | 0.320535 | 0.146876 | V2 / 17.5 | F+ | F+ | F+ | F+ |
| Q03 | P | 0.283474 | 0.132471 | V2 / 30.5 | F+ | N− | N− | N− |
| Q04 | P | 0.252546 | 0.016419 | V1 / 27 | F+ | N− | N− | N− |
| Q05 | P | 0.238538 | 0.078095 | V2 / 17.5 | F− | N− | N− | N− |
| Q06 | P | 0.190681 | 0.018925 | V1 / 3.5 | F+ | N− | N− | N− |
| Q07 | P | 0.230535 | 0.111250 | V2 / 30 | F+ | N− | N− | N− |
| Q08 | P | 0.254112 | 0.035500 | V3 / 55.5 | F+ | N− | N− | N− |
| Q09 | P | 0.265715 | 0.073721 | V4 / 4.5 | F+ | N− | N− | N− |
| Q10 | P | 0.319240 | 0.061355 | V3 / 40.5 | F− | F− | N− | F− |
| Q11 | P | 0.247220 | 0.039279 | V1 / 1.5 | F− | N− | N− | N− |
| Q12 | P | 0.294654 | 0.060461 | V3 / 54.5 | F− | N− | N− | F− |
| Q13 | P | 0.283129 | 0.032823 | V4 / 43.5 | F− | N− | N− | N− |
| Q14 | N | 0.291538 | 0.060215 | V3 / 50.5 | F− | N+ | N+ | N+ |
| Q15 | P | 0.263141 | 0.038680 | V4 / 51 | F− | N− | N− | N− |
| Q16 | N | 0.286814 | 0.099575 | V2 / 15.5 | F− | N+ | N+ | N+ |
| Q17 | P | 0.228276 | 0.034452 | V4 / 33.5 | F− | N− | N− | N− |
| Q18 | N | 0.291915 | 0.081251 | V4 / 43.5 | F− | N+ | N+ | N+ |
| Q19 | P | 0.239293 | 0.041008 | V4 / 56 | F− | N− | N− | N− |
| Q20 | N | 0.206537 | 0.023906 | V2 / 30.5 | F− | N+ | N+ | N+ |

With only four absent queries, the 20% training limit requires zero accepted negatives in every fold. The near-matches overlap real matches in score, so this is costly. Both threshold rules reject all four negatives in the held-out evaluation and lose valid retrievals for Q03, Q04, Q06, Q07, Q08, and Q09. Adding the margin raises held-out false rejections by one and leaves end-to-end success at 5/20. The final fit accepts Q02 correctly and returns wrong moments for Q10 and Q12. Cosine and margin are ranking statistics. Their distributions can change with the archive or view strategy.

### Reproduce Stage 3

These commands reuse the Stage 2 letterbox index. Use `--rejection score-only` to run the single-threshold rule. Use `--thresholds` to load a different calibration file.

```shell
python scripts/prepare_stage3.py --previous-queries data/stage2/queries.json --packet ../AI2SEE_Stage_3.zip --out data/stage3/queries.json
python main.py search --index data/stage2/letterbox/index --queries data/stage3/queries.json --out data/stage3/answers.json --details-out data/stage3/evidence.json
python -m scripts.evaluate_rejection --evidence data/stage3/evidence.json --labels results/stage3/labels.json --report data/stage3/evaluation.json --thresholds-out data/stage3/thresholds.json
python main.py contact-sheet --videos data/stage2/videos --answers data/stage3/answers.json --out data/stage3/contact-sheet.png
python -m unittest discover -s tests -v
```

## Data credit

The supplied local footage comes from MEVA, the Multiview Extended Video with Activities dataset, by Kitware Inc. and IARPA. AI2SEE selected, trimmed, muted, and transcoded these excerpts for the assessment. See the packet's `CREDIT.txt` for source offsets and full attribution. [MEVA](https://mevadata.org/), [MEVA data license](https://mevadata.org/resources/MEVA-data-license.txt)
