# Vietnamese Doc-to-LoRA Implementation Plan

**Goal:** Prepare Vietnamese QA training data, translate the official Loong benchmark, and run both training stages on Vast.ai.

**Architecture:** Keep the Sakana checkpoint architecture and trainer entry point. Exchange split-specific Parquet via the private Hub dataset repo. Install Hy-MT3 in an independent environment and use a locally resumable translation journal.

**Tech stack:** Python, PyArrow, Hugging Face, Transformers, PyTorch, vLLM, Bash, uv, tmux.

**Spec:** Approved workflow and ViHERMES split in the conversation.

## Checks

- [x] Validate both YAML configs against the training argument schema; check continuation, checkpoint cadence, split paths, and chunk capacity.
- [x] Prepare ViQuAD (including unanswerable rows), VIMQA (train/validation only, thresholds checked after filtering), and ViHERMES (85/15 connected source-document groups). Exercise export with the released data.
- [x] Implement Loong translation with bounded local inference, protected markup, source evidence locations, and a recoverable journal. Verify all source documents resolve and test chunking and resume.
- [x] Verify local credential checks and Bash bootstrap syntax; use the same loader contract for smoke and production on Vast.ai.
- [ ] Run Hy-MT3 inference and Vast.ai smoke training on a CUDA GPU.

The VIMQA minimum counts training groups with at least three distinct questions; valid smaller groups are kept. Checkpoint publishing keeps both stages under separate Hub paths, including their final step checkpoints.
