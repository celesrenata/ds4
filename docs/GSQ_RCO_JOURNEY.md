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

## 2025-11-27 Full checkpoint inventory (all 6 files, 1043 tensors, validated)
Command: `gguf-tools/deepseek41_inspect_coder.py /Users/celes/ai/models/deepseek-1017-coder -o docs/data/coder_manifest.json`. All offsets aligned (32), all tensors inside their files, count equals `split.tensors.count`.
- Bytes by type: IQ1_M 29.73 GB (60 tensors), IQ2_XXS 24.52 GB (42), IQ2_XS 11.78 GB (18), Q5_K 5.33 GB (244), Q8_0 0.39 GB (80), BF16 0.20 GB (67), F32 0.16 GB (531), IQ4_NL 110.60 GB (1, Engram).
- Routed experts per layer (40 layers, 192 experts, [5120,2304,192]): 14 layers all IQ1_M; 2 layers gate/up IQ1_M + down IQ2_XXS; 5 layers all IQ2_XXS; 9 layers gate/up IQ2_XXS + down IQ1_M; 5 layers gate/up IQ2_XS + down IQ1_M; 3 layers gate/up IQ2_XXS + down IQ2_XS; 1 layer gate/up IQ2_XS + down IQ2_XXS; 1 layer all IQ2_XS. Gate/up and down types differ in many layers, so dispatch must be per tensor.
- Required expert kernels: **IQ1_M, IQ2_XXS, IQ2_XS**. Engine has IQ2_XXS. IQ2_XS appears only in a type-size table (`ds4.c` line 2962); no IQ2_XS or IQ1_M Metal code.
- Engram: one tensor `per_layer_token_embd.weight` [256, 768022850] IQ4_NL, 110,595,290,400 bytes = 768,022,850 x 144. **Confirms 144-byte rows** (8 x 18-byte blocks). Row count is below 2^32 but byte offsets exceed 4 GiB. Rows = 48 heads x about 16.0M. The file is shard 6 and carries `split.no=5`.
- Backbone also holds `blk.{1,14}.engram_kv.weight` [6144,25600] **Q5_K** and `engram_gate.weight` [5120,4] F32. The current fork stores `engram_kv` as E4M3 with block scales (`ds4.c` ~44031) and has an F16/dense-quant branch at ~6664; a Q5_K matmul for it needs verifying.

## Correction to design.md
`DS4_N_EXPERT` is not a compile-time constant. It is `g_ds4_shape.n_expert`, set from per-variant `ds4_shape` tables (`ds4.c` ~618-900; V4.1 uses 384). T6 becomes: add a 192-expert V4.1 Coder shape variant (and its selection) rather than rework the checks.

## Metadata mismatch with the fork's V4.1 loader
Fork loader (`ds4.c` ~3791, 7567-7631, 42650-42658) expects HF-style keys: `deepseek41.num_hidden_layers`, `n_routed_experts`, `engram.encoding = e4m3_e8m0_32_row264`, `engram.rows`, `engram.primes`, `engram.multipliers`, `engram.compressed_vocab_size`, `engram.pad_id`, `engram.layer_ids`. Coder uses llama.cpp-style keys: `block_count`, `expert_count`, `ple.layers`, `ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`, `engram.token_map`, `engram.pad_token_id`.
Candidate lossless mapping (to prove in T5 by hash tests): primes[48] = `ple.head_vocab_sizes`; multipliers = `ple.layer_multipliers` (8 = 2 layers x 4); layer_ids = `ple.layers`; pad_id = `engram.pad_token_id`; compressed_vocab_size = max(token_map)+1; rows[layer] = sum of that layer's head vocab sizes (head_offsets give each head's base row). Not yet verified against the fork's hash code.
