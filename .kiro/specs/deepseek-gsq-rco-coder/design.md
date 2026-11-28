# Design: native GSQ-RCO Coder support

## 1. Verified facts (checked 2025-11-27)
Checkpoint metadata read from shard 00001 (5.78 MB, metadata only, 0 tensors, `split.no=0`, `split.count=6`, `split.tensors.count=1043`):
- arch `deepseek41`, 40 blocks, embd 5120, 64 heads, 1 KV head, key/value len 512, q_lora 1280, output groups 8 / lora 1024.
- `expert_count=192`, `expert_used_count=6`, `expert_feed_forward_length=2304`, shared experts 1, `expert_weights_scale=1.5`, norm true, gating func 4, `hash_layer_count=0`.
- context 1048576, YaRN factor 16 over 65536, sliding window 128, indexer top_k 512, compress ratios list of 43.
- Engram is exposed as PLE: `ple.layers=[1,14,...]`, `ple.ngram_size=4`, `ple.heads_per_ngram=8`, `ple.layer_multipliers` (list of 8 shown), `ple.head_offsets` and `ple.head_vocab_sizes` (48 each, about 16M rows per head), `engram.token_map` (129280 entries), `engram.pad_token_id=2`, `embedding_length_per_layer_input=256`.
- Published files are 5 backbone shards (00001 metadata, 00002-00005 weights) plus the Engram file as the 6th shard. Total backbone 72.1 GB. There is no `...-00006-of-00006.gguf` file on the hub; llama.cpp users symlink it. The loader must resolve shard 6 to the Engram file itself.
- License MIT. Expert manifest `expert-selection/...kept-experts.json` is published; the README says the router tensors are already compacted, so the manifest is informational (to be confirmed against tensor shapes, task T3).
- Disk: 418 GB free on `/`. Required: about 183 GB. Fits, but leaves about 235 GB.

## 2. Repository facts (worktree `.worktrees/gsq-rco-coder`, branch `feature/deepseek-gsq-rco-coder`, base `v41-1017-fork` 1334aa8, which contains reference e61b719)
- `DS4_N_EXPERT` is a compile-time constant checked by `config_expect_u32("expert_count", ..., DS4_N_EXPERT)` in `ds4.c` (about lines 7325, 7423, 7493, 7754). The 192-expert variant fails these checks today. This is the first required change.
- `ds4.c` already parses a PLE block for the `qwen4exp` architecture (`g_ds4_qwen4_ple`, multipliers, head offsets, head vocab sizes, around lines 7800-7840). The DeepSeek V4.1 key names differ (`deepseek41.ple.*`, `deepseek41.engram.*`). The reuse candidate is that parser plus `ds4_engram.c` (680 lines); equivalence needs proof (T5).
- Expert type dispatch contains IQ2_XXS-only checks (`ds4.c` about 8983, 9093, 10846, 11130). Per-tensor type use in Coder is unknown until the manifest exists (T2).
- `download_model.sh` has targets `ds41f-q1/q2/q4/mxfp4/vision`; the coder target is new.

## 3. Open points (must be measured, not assumed)
1. Tensor type inventory of shards 2-5 (needs about 72 GB downloaded).
2. Whether PLE/Engram rows are 144 bytes (8 x 18-byte IQ4_NL blocks per 256 values).
3. Whether the loader's tensor/shard model supports an external Engram GGUF as shard 6.
4. Whether the DSpark drafter matches this target's hidden state.
5. Current production binary, model path, launch args (the symlinked `ds4flash.gguf` targets `/Users/celes/ai/models/deepseek-v4-gguf/`, which does not exist on this machine, so the production model is elsewhere; to be found).

## 4. Approach
Variant-aware specialization, not engine redesign: replace `DS4_N_EXPERT` equality checks with a `ds4_model_variant` carrying validated `n_expert` for the DeepSeek V4.1 path; keep 384 as an allowed value. Add an inspection tool (Python, `gguf-tools/deepseek41_inspect_coder.py`) that outputs the manifest, then drive Metal kernel work from the real type inventory. Reuse existing engram prefetch, dedup, rollback logic.

## 5. Memory model
Peak = backbone (67.2 GiB) + Metal scratch + attention/compressed/indexer state + Engram staging + DSpark + reserve. All terms measured at runtime; no figure above is a measurement yet.
