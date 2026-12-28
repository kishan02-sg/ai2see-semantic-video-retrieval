# Agent log

## Stage 1

- **Instruction.** Read the packet, implement its CLI, and test the supplied clips locally. Keep the video, frame images, archive, model cache, and index out of Git.
- **Check.** Built the index offline and queried it in a fresh Python process. Verified all five answer IDs, schema, scores, and timestamps against the saved index. Checked the selected frames in the local contact sheet.
- **Decision.** Recorded Q05 as a miss because the bus was still visible. Kept the original baseline answer and documented the query ablation. Committed the text answers and the command to reproduce the local contact sheet.

## Stage 2

- **Instruction.** Run the frozen Stage 1 code on the combined packets before editing. Compare center crop, letterbox, and tiled letterbox with the same CLIP weights, timestamps, questions, and ranking rule.
- **Check.** Inspected Q08 in the original gym and hallway frames before editing. The frozen result selected a hallway table. In the gym, CLIP's center crop excluded near-bleacher context and a section of the drinks table. Predicted that the bottom-left tile could make the dispensers easier to retrieve.
- **Decision.** Letterboxing recovered Q08. The tiled index instead ranked a hallway table tile first. Reviewed the original frames and neighboring timestamps, and kept center crop as the default because tiling added index cost without adding a confirmed match on this set.
- **Verification.** Passed the letterbox, overlapping tile, and max-over-views tests. Reproduced the frozen answers with the current default and confirmed that the original Stage 1 index still returns its committed answers.
