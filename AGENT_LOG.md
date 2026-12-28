# Agent log

## Stage 1

- **Instruction.** Read the packet, implement its CLI, and test the supplied clips locally. Keep the video, frame images, archive, model cache, and index out of Git.
- **Check.** Built the index offline and queried it in a fresh Python process. Verified all five answer IDs, schema, scores, and timestamps against the saved index. Checked the selected frames in the local contact sheet.
- **Decision.** Recorded Q05 as a miss because the bus was still visible. Kept the original baseline answer and documented the query ablation. Committed the text answers and the command to reproduce the local contact sheet.

## Stage 2

- **Instruction.** Run the frozen Stage 1 code on the combined packets before editing. Compare center crop, letterbox, and tiled letterbox with the same CLIP weights, timestamps, questions, and ranking rule.
- **Check.** Inspected Q08 in the original gym and hallway frames before editing. The frozen result selected a hallway table. In the gym, CLIP's center crop excluded near-bleacher context and a section of the drinks table. Predicted that the bottom-left tile could make the dispensers easier to retrieve.
- **Decision.** Letterboxing recovered Q08. The tiled index ranked a hallway table tile first. After reviewing the original frames and neighboring timestamps, kept center crop as the initial comparison default.
- **Verification.** Passed the letterbox, overlapping tile, and max-over-views tests. Reproduced the frozen answers with the center strategy and confirmed that the original Stage 1 index returns its archived answers.

## Stage 2 follow-up

- **Instruction.** Score max and mean fusion from the existing image embeddings. Use the same frame-review grades and apply the default-selection rule.
- **Check.** Aligned the cached frame rows and rescored the original queries. The contact sheets confirmed that max traded the Q10 partial for Q12, and mean recovered Q08 while losing Q01 and the Q10 partial.
- **Decision.** Shipped letterbox to preserve frame-edge evidence with one embedded view per frame. The root answer file now records the 13 letterbox answers, with the earlier five saved in the Stage 1 archive.

## Stage 3

- **Instruction.** Save the frozen Stage 2 results first, keep ranking unchanged, and compare always-return with score-only and score-plus-margin rejection.
- **Check.** Reproduced the 20 frozen answers in always-return mode. Inspected source frames and neighboring timestamps to separate absent requests from present events retrieved at the wrong moment, including the V4 exchange in Q19.
- **Decision.** Used leave-one-out to estimate the effect of the rule fitted under the false-accept cap. Score-plus-margin rejected the four absent requests and rejected 15 of 16 positives in those folds. Kept those counts separate from the root answers generated using the all-label threshold fit.
- **Verification.** Checked inclusive threshold edges, the two-field rejection schema, and retained raw scores and margins in the evidence file. Verified that the archived Stage 2 answers still match the previous root file.

## Stage 3 follow-up

- **Instruction.** Replace the false-accept cap with balanced presence accuracy, breaking ties by end-to-end success and then fewer false rejects. Keep letterbox ranking and use the 20 existing manual reviews.
- **Experiment.** Checked the cached center, letterbox and tile indexes for identical frame order, timestamps and encoder. Encoded text only. Extracted both temporal windows, three peak gaps, view agreement and generic phrase scores without label input. Fitted each of 19 rules on each set of 19 training queries and pooled the held-out predictions. The [comparison](results/stage3/evaluation.json) includes every decision and the separate all-label fits.
- **Decision.** I set a minimum of 12 present queries retained out of 16 for both evaluations. Video agreement led LOO at 62.5% balanced presence, 2/4 false accepts, 4/16 false rejects and 8/20 end-to-end, but requires three indexes. Both window means achieved 59.375%, 3/4, 1/16 and 7/20 on letterbox alone. I chose the two-second radius for its wider Q20–Q06 gap. At the all-label threshold of 0.18428603890869352, only Q20 is rejected. That fit gives 3/4 false accepts, 0/16 false rejects and 8/20 successes. Held-out Q06 failed, so there is no held-out end-to-end gain over always-return.
- **Verification.** Reproduced all 20 baseline answers. Verified the CLI decisions against the saved fits, original winners, output schema and boundary cases. All 16 tests passed. The experiment used no new image embeddings or dependencies.

## Stage 4

- **Instruction.** Preserve ordinary letterbox retrieval and the Stage 3 mean gate. Split ordered requests, return the requested event, check the reverse order, and measure one repeated-search improvement on the same public inputs.
- **Check.** Saved the Stage 3 single-prompt answers on all 24 requests before editing. Reviewed the original frames, neighbors and reverse probes locally. In the first temporal trial the bus at 16.5 s had yet to cross the lift. The dark-clothed walker at 38 s was too early for the requested sequence.
- **Decision.** Changed the proposed peak timestamp to a central sample of each high-scoring run and suppressed weaker peaks within two seconds. This moved the results to 18 s and 50 s. The public examples informed that change. I counted 3/4 requested timestamps and 2/4 fully supported pairs, with only one correct reverse decision. Q23's bag was already on the shoulder at 48 s.
- **Verification.** Accepted bounded text caching after all 24 answers matched across both settings. Median repeated latency fell from 48.1146 to 0.2201 ms. The fresh-process time to first result increased in the cached run. All 28 tests passed. The three builds had identical arrays and the ordinary CLI reproduced the submission. Source media and contact sheets stayed local.
