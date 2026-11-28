# GSQ-RCO Coder engineering journey

## 2025-11-27 Provenance audit
- Checkout at start: `/Users/celes/sources/celesrenata/ds4`, branch `v41-1017-upstream`, HEAD `b99be0c`. This is NOT the reference commit lineage: `e61b719` (packed-expert redirect) is not an ancestor of it. Branch has 9 commits the fork lacks; the fork has 61 commits it lacks (merge-base `b3f5018`).
- `e61b719` is on `origin/main` and `v41-1017-fork`. Chosen base: `v41-1017-fork` tip `1334aa8` (contains `e61b719`). Reversible: the worktree is separate and the original checkout is untouched.
- Untracked in the original checkout: `.agents/`, `.worktrees/`, `result`, three test binaries. Nothing modified or reset.
- Remotes: origin (celesrenata), upstream/antirez, argonaut, lukeck.
- Hardware: 18 cores, hw.memsize 137438953472 (128 GiB). Metal working-set, wired limit, bandwidth, SSD figures not yet measured.
- Models: `gguf/*.gguf` in the repo are symlinks into `/Users/celes/ai/models/deepseek-v4-gguf/`, which does not exist. Production model location is unresolved.

## 2025-11-27 Checkpoint facts
- HF revision `54229d38d588a66d1c6cff08af7b281b9326c656`. Five backbone files exist (named of-00006); the sixth shard is the Engram file under another name. See design.md section 1.
- Downloaded so far: shard 1 (5.78 MB) and README to `/Users/celes/ai/models/deepseek-1017-coder/`.
- Finding: existing loader hard-codes 384 experts; Coder (192) cannot load without T6.

## 2025-11-27 Downloader, inspector, first tensor facts (shard 2 of 5)
- Added `ds41f-gsq-rco-coder` to `download_model.sh` (pinned revision, size check, resume, 20 GiB space reserve, `--dir`). Failure: I briefly ran two downloaders on shard 3 at once; the file grew past its expected length (20.05 GB vs 19.94 GB). The script correctly refused it. I deleted that partial and resumed. Lesson: one writer per file.
- Added `gguf-tools/deepseek41_inspect_coder.py` (headers only, fail-closed on type, alignment, EOF, count, missing shard).
- Shard 2 (307 tensors, data_start 19136, alignment 32) by bytes: IQ1_M 14.37 GB, IQ2_XXS 2.92 GB, Q5_K 2.26 GB, Q8_0 0.12 GB, BF16 0.06 GB, F32 0.04 GB.
- Routed experts in layer 3 are **IQ1_M** (`ffn_{gate,up,down}_exps` [5120,2304,192]); some layers use IQ2_XXS. Router `ffn_gate_inp` is [5120,192] BF16, already compacted. Dense attention is Q8_0/Q5_K; `token_embd`/`output` are Q5_K.
- Consequence: IQ1_M is required (design open point 1 resolved in part). `ds4_metal.m` and `metal/` have no IQ1_M code; `ds4.c` has one mention. This is upstream PR #1291 territory (task T8). Q5_K already has code in both files; whether it covers all paths (expert-free dense, prefill) is not yet verified.
