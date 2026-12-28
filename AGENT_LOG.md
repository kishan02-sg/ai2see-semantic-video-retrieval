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
