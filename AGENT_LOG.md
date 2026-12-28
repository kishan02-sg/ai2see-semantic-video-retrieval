# Stage 1 agent log

- **Instruction.** Read the packet, implement its CLI, and test the supplied clips locally. Keep the video, frame images, archive, model cache, and index out of Git.
- **Check.** Built the index offline and queried it in a fresh Python process. Verified all five answer IDs, schema, scores, and timestamps against the saved index. Checked the selected frames in the local contact sheet.
- **Decision.** Recorded Q05 as a miss because the bus was still visible. Kept the original baseline answer and documented the query ablation. Committed the text answers and the command to reproduce the local contact sheet.
