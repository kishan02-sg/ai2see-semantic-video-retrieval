# AI2SEE semantic video retrieval

Stage 1 searches a folder of MP4s with natural language and returns the highest-scoring frame across the collection. The index and the model run on CPU.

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

The evaluator can use its own paths and filenames. `search` accepts a JSON array of `{id, text}` objects and writes one `{id, status, video_id, time_s, score}` record per query in input order. The video ID is the MP4 filename stem.

```shell
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

These commands reproduce the Stage 1 run with the extracted packet and generate the contact sheet locally.

```shell
python main.py index --videos data/videos --out index
python main.py search --index index --queries data/queries.json --out answers.json --benchmark-repeats 5
python main.py contact-sheet --videos data/videos --answers answers.json
```

The sheet at `data/contact-sheet.png` labels each winning frame with the query ID, video ID, timestamp, and score. It contains source imagery and stays local. The committed `answers.json` is the text record of those frames.

The `query` command prints alternatives across the archive.

```shell
python main.py query --index index --text "a person on a bicycle" --top-k 5
```

## Design

- **Sampling.** PyAV decodes in display order. The first available frame at or after each 0.5-second sampling point is selected once. Each index row stores the frame's actual presentation timestamp relative to the MP4 start. The half-second interval gives a short action more sampling opportunities than a one-second interval. Use `--sample-interval 1` to reduce CPU embedding work.
- **Encoder.** Use `openai/clip-vit-base-patch32` at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, with the repository's `pytorch_model.bin` weights and matching image processor and tokenizer. Inference uses FP32 on CPU, up to four PyTorch intra-op threads, and batches of eight images by default. [Model card](https://huggingface.co/openai/clip-vit-base-patch32)
- **Index and ranking.** `index/frames.npz` stores normalized frame embeddings, video IDs, timestamps, and model settings. A new search process loads that cache and only embeds the query text. The ranking score is raw cosine similarity between normalized text and frame vectors. Higher scores rank first, with index order breaking ties. `FOUND` means the baseline returned its strongest candidate. Each query gets a single best frame, including queries whose requested event is absent or depends on temporal order.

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

## Data credit

The supplied local footage comes from MEVA, the Multiview Extended Video with Activities dataset, by Kitware Inc. and IARPA. AI2SEE selected, trimmed, muted, and transcoded these excerpts for the assessment. See the packet's `CREDIT.txt` for source offsets and full attribution. [MEVA](https://mevadata.org/), [MEVA data license](https://mevadata.org/resources/MEVA-data-license.txt)
