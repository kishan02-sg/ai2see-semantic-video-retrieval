# AI2SEE semantic video retrieval

The CLI searches a folder of MP4s with natural language. The CPU index uses letterboxed full frames by default. Stage 4 checks event order for two-clause requests. Other queries retain the Stage 3 ranking and rejection rule.

## Setup

Use Python 3.12 on Windows or x86-64 Linux. Run the commands below from the repository root in PowerShell.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux, create and activate the environment with `python3.12 -m venv .venv` and `source .venv/bin/activate`. Adjust the archive path to its location. The first model load downloads weights from Hugging Face to `.model-cache/`. After that download, set `HF_HUB_OFFLINE=1` to run using the local cache.

## Run

The evaluator can use its own paths and filenames. `search` accepts a JSON array of `{id, text}` objects and writes one record per query in input order. A `FOUND` record contains `id`, `status`, `video_id`, `time_s`, and `score`. A `NOT_FOUND` record contains only `id` and `status`. The video ID is the MP4 filename stem. The [current answers](answers.json) cover all 24 Stage 4 queries. Earlier submissions remain in the [Stage 3 archive](results/stage3/answers.json) and [Stage 2 archive](results/stage2/letterbox.json).

```shell
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

## Stage 4 · Temporal reasoning and repeated search

### Final summary

1. Stage 1 sampled every 0.5 s and ranked CLIP frame embeddings by cosine.
2. Stage 2 kept letterbox for edge coverage. Tiles added no confirmed matches.
3. Stage 3 introduced rejection using a ±2 s mean cosine of at least 0.18428603890869352.
4. Stage 4 searches for ordered events and caches repeated text embeddings. [Earlier experiments and reproduction](EARLIER_STAGES.md)

### Method

For `A before B` and `A after B`, return A. The latter searches B first. For `After A, show B` and `A then B`, return B. The parser can resolve “there” from a destination in the other clause. It handles two clauses and has no identity tracker.

Score each clause separately. Within each video, keep contiguous runs above or equal to both the archive and video midpoint between median and maximum cosine. Suppress runs with a stronger peak within ±2 s of their peak. Take the middle sample (stronger of two central samples) and apply the Stage 3 mean gate there. These score intervals approximate event boundaries.

Search all surviving pairs within a video. Require the first interval to end by the second's start, with distinct increasing sample times. Maximize the smaller representative cosine, then prefer the shorter end-to-start gap. There is no maximum gap because the packet specifies no time limit. This can connect unrelated actions. With no valid pair return `NOT_FOUND`. [Details](results/stage4/details.json) include both events. Failed searches show independent candidates for inspection.

### Manual review

The packet supplies no labels. I inspected the footage and neighboring frames. The check marks grade the requested timestamp. Both-event verification separately requires correct evidence at both selected times.

| Query | Single prompt, s | Ordered times, s | Returned, s | Visible evidence |
| --- | --- | --- | --- | --- |
| Q05 V2 | 17.5 ✗ | 18.5 → 49 | 49 ✗ | Bus still crossing at 18.5. The pedestrian walks left at 49 but a distant bus is visible. At 47 the road is clear. |
| Q22 V2 | 17.5 ✗ | 18 → 30.5 | 18 ✓ | At 17.5 the bus body is just short of the lift. At 18 it visibly crosses in front. The cyclist appears later. |
| Q23 V4 | 48 ✓ | 48 → 54 | 54 ✓ | Both targets show the shoulder bag. The predicted bend at 48 is wrong. The customer is bending at 33.5 and upright by 36. |
| Q24 V3 | 54.5 ✓ | 48.5 → 50 | 50 ✓ | Light blue has reached the table by 48.5. The person in dark clothing walks left at both targets. |

**Requested timestamps improved from 2/4 to 3/4.** Both events were supported for 2/4. All 20 other answers stayed identical, including Q21 at V2 49 s, left of the red SUV. Overall manual successes including correct rejections went from 11/24 to 12/24. The Q22 judgment depends on requiring visible overlap. These are development examples. I changed [peak selection](results/stage4/peak-trial.json) after seeing the bus too early at 16.5 and the walker too early at 38. [Frozen results](results/stage4/baseline.json) · [All judgments](results/stage4/review.json)

**Reverse checks.** None repeated the forward pair. Only Q22 correctly returned `NOT_FOUND`. Q05 returned cyclist frames at 29 → 30.5. Q23 returned 54 → 56 without a bend, though an earlier shoulder-to-bend sequence exists at 21 → 33.5. Q24 returned 50 → 55.5 when light blue had already arrived. Numeric order alone cannot establish action identity, disappearance or first arrival. [Reverse evidence](results/stage4/reversed.json)

### CPU performance

Windows, i5-1235U, 7.68 GiB usable RAM, four Torch threads, Python 3.12.16, Torch 2.9.1+cpu, Transformers 4.57.3, PyAV 16.1.0, NumPy 2.2.6, Pillow 12.2.0. Each build used the same 480 letterboxed frames, FP32 weights and batch size eight. The index arrays were identical.

| Measurement | Single prompt | Temporal, cache off | Temporal, cache on |
| --- | ---: | ---: | ---: |
| Build / decode / embed (s) | 103.314 / — / — | 118.562 / 46.795 / 63.699 | 124.718 / 48.888 / 67.533 |
| Index bytes | 1,000,974 | 1,000,974 | 1,000,974 |
| Search model load (s) | 0.7370 | 0.7970 | 0.7363 |
| Cold to first result (s) | 15.309 | 16.219 | 18.884 |
| All p50 / p95 (ms) | 41.009 / 100.290 | 48.115 / 94.170 | 0.220 / 3.071 |
| Ordinary p50 / p95 (ms) | 40.122 / 98.305 | 45.358 / 70.722 | 0.209 / 0.546 |
| Order requests p50 / p95 (ms) | 51.206 / 107.982 | 86.415 / 112.415 | 2.110 / 5.749 |

One fresh process per column. Cold time starts before library imports with weights on disk. Build excludes model loading. After one full warm-up, eight public-list passes timed 192 individual calls (160 ordinary, 32 order requests), including parsing, text lookup or inference, scoring and checks, excluding file I/O. Single prompt encodes one text even on order requests.

A per-index, in-process LRU stores up to 256 text embeddings. The final two columns isolate caching. All 224 timed text lookups hit after warm-up. All 24 answers matched with caching on and off. New text still incurs inference. This optimization provides no indexing or cold-start benefit. [Raw measurements](results/stage4/)

## Reproduce Stage 4

Run after setup with the local ZIPs one directory above the repository. Stage 4 supplies the combined public query list. The first two packets provide the clips.

```powershell
python scripts/prepare_stage2.py ../AI2SEE_Stage_1.zip ../AI2SEE_Stage_2.zip
python -m zipfile -e ../AI2SEE_Stage_4.zip data/stage4
python main.py index --videos data/stage2/videos --out data/stage4/cached
python main.py search --index data/stage4/cached --queries data/stage4/all_public.json --out data/stage4/answers.json --details-out data/stage4/details.json
python -m scripts.check_order --index data/stage4/cached --queries data/stage4/all_public.json --out data/stage4/reversed.json
python main.py contact-sheet --videos data/stage2/videos --answers data/stage4/answers.json --out data/stage4/contact-sheet.png
python -m unittest discover -s tests -v
```

Rebuild for independent timings if desired. The same index can serve all three modes. Use `--single-prompt --no-text-cache` on `main.py search` for the frozen behavior or `--no-text-cache` alone for uncached temporal search.

```powershell
$env:HF_HUB_OFFLINE = '1'
foreach ($mode in 'single','uncached','cached') {
    python main.py index --videos data/stage2/videos --out "data/stage4/$mode" | Set-Content -Encoding ascii "data/stage4/index-$mode.json"
    python -m scripts.benchmark_stage4 --mode $mode --index "data/stage4/$mode" --queries data/stage4/all_public.json --out "data/stage4/search-$mode.json"
}
```

The `query` command prints raw ranked alternatives across the archive for inspection.

```shell
python main.py query --index index --text "a person on a bicycle" --top-k 5
```

## Design

- **Sampling.** PyAV decodes in display order. The first available frame at or after each 0.5-second sampling point is selected once. Each index row stores the frame's actual presentation timestamp relative to the MP4 start. The half-second interval gives a short action more sampling opportunities than a one-second interval. Use `--sample-interval 1` to reduce CPU embedding work.
- **Encoder.** Use `openai/clip-vit-base-patch32` at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, with the repository's `pytorch_model.bin` weights and matching image processor and tokenizer. Inference uses FP32 on CPU, up to four PyTorch intra-op threads, and batches of eight images by default. [Model card](https://huggingface.co/openai/clip-vit-base-patch32)
- **Index and ranking.** `index/frames.npz` stores normalized frame embeddings, video IDs, timestamps, and model settings. A new search process loads that cache and embeds the query text. The ranking score is raw cosine similarity between normalized text and frame vectors. Higher scores rank first, with index order breaking ties. The rejection rule checks the top candidate after ranking.

## Data credit

The supplied local footage comes from MEVA, the Multiview Extended Video with Activities dataset, by Kitware Inc. and IARPA. AI2SEE selected, trimmed, muted, and transcoded these excerpts for the assessment. See the packet's `CREDIT.txt` for source offsets and full attribution. [MEVA](https://mevadata.org/), [MEVA data license](https://mevadata.org/resources/MEVA-data-license.txt)
