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

## 2025-11-28 Production state (corrects earlier assumption)
- Running mastermind (pid 42889) is **not Q1**. It is `/nix/store/81pvwdqp...-ds4-unstable-2026-11-21-fork-q1-metal-upstream-ed0accc/bin/ds4-server -m /Users/celes/ai/models/ds4/DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf --ssd-streaming --ssd-streaming-cache-experts 70GB --power 100 --threads 18 --host 127.0.0.1 --port 8085 --ctx 163840 --batched-session 1 --kv-disk-dir /Users/celes/ai/kv-cache/deepseek-v4.1-flash-1017 --kv-disk-space-mb 245760`. Binary revision `ed0accc` (branch q1-metal-upstream).
- The Q1 file exists at `/Users/celes/ai/models/ds4/DeepSeek-V4.1-Flash-1017-Q1.gguf` but is not what is served.
- Memory at that moment: 80 GiB wired, about 6 GiB free, server footprint 73 GB, swap 2.36/4 GB used, `iogpu.wired_limit_mb=120000` (already raised by someone; not changed by me). **No GPU inference of the Coder can run while the production server is up.**

## 2025-11-28 Metadata and Engram equivalence (proven)
- Coder Engram hash metadata equals the fork's byte for byte: multipliers == `ple.layer_multipliers`, primes == `ple.head_vocab_sizes`, token_map equal, pad id 2 == token_map[2], per-layer rows [384006168, 384016682] == sums of head vocab sizes, head offsets cumulative. The existing `ds4_engram_hash` applies unchanged; the Coder's single table is the fork's two tables concatenated.
- Tokenizer tokens and merges identical; only `add_bos_token` differs (fork False, Coder True) and the chat template text differs. ds4 renders its own V4.1 prompt; check BOS handling at first inference.
- `blk.{1,14}.engram_gate` == f32(engram_q_norm * engram_k_norm) of the fork, **bit-exact for all 20480 values in both layers**. The fork kernel only uses that product, so gate + ones vector reproduces it exactly.

## 2025-11-28 Implemented
- `ds4_engram`: per-table row format; IQ4_NL 144-byte rows decoded exactly as ggml `dequantize_row_iq4_nl` (F32, no BF16 rounding). Tests: synthetic rows past 8 GiB, real rows at 0, 4 GiB and 64 GiB boundaries, layer-14 start, last row; batch path dedup/order; NaN scale rejected. Mutations (nibble order, codebook value, block stride) all killed.
  - Open: whether the reference (llama.cpp / Maya) rounds Engram values to BF16 before `engram_kv`. Exact F32 chosen; to verify at first-logit parity.
- Fixed GGUF geometry bugs in `gguf_types`: IQ4_NL was 256/50 (now 32/18), Q8_1 was 32/40 (now 32/36). Geometry test added.
- Pre-existing fork bug: `tests/test_deepseek41_gguf` did not compile (PF router registration not guarded for DS4_NO_GPU). Fixed.
- Composite manifest: `gguf-tools/deepseek41_coder_manifest.py` writes a 5.9 MB GGUF header (ds4 V4.1 metadata copied from a ds4 1017 GGUF, each Coder value cross-checked) plus a tensor directory addressing a composite space. `ds4.c` `model_open_composite` maps the header and shards 2-5 MAP_FIXED into one region (no copy); the Engram file is read by path. `tests_verify_coder_manifest.py`: 1044 tensors resolve to their original offsets.
- Loader: `ds4.variant=gsq-rco-coder` selects a 192-expert V4.1 shape; `engram.encoding=iq4_nl_row144` path in validation, unmap and graph Engram open.
- `ds4 --cpu --inspect` on the manifest: composite map + metadata validation pass (11 MB peak RSS), then stops at tensor type validation (below). Q1 inspect unchanged.

## 2025-11-28 Remaining type gaps (V4.1 graph accepts only these types)
| Tensor | V4.1 graph accepts | Coder |
|---|---|---|
| token_embd | F16 or Q6_K | Q5_K |
| attn_output_a/b (grouped kernels) | Q8_0 only | Q5_K |
| attn_compressor_kv/gate, indexer attn_k/attn_q_b/proj | F16 | BF16 |
| hc_attn_fn, hc_ffn_fn | F16 | F32 |
| ffn_gate_inp (router) | F32 | BF16 (exact F32 expansion possible: about 157 MB) |
| engram_kv, shexp, output | dense quant incl. Q5_K (to verify on Metal paths) | Q5_K |
| routed experts | IQ1_S, IQ2_XXS gate/up, Q2_K down | IQ1_M, IQ2_XS, IQ2_XXS (incl. down) |
Converting BF16 or F32 to F16 is lossy and is not allowed by the spec. Exact options: native BF16/F32 kernels, or exact BF16->F32 expansion where an F32 path exists.

## 2025-11-28 Kernels, first inference, parity, first optimization
- Production is supervised by launchd agent `com.celes.deepseek-v41-1017-server` (KeepAlive). A plain SIGTERM is undone within seconds; use `launchctl bootout` / `bootstrap`. My first "stop" was undone this way; the expert unit test ran beside a reloading server (it only needs about 2 GB).
- Metal IQ1_M and IQ2_XS routed experts: decode (`kernel_mul_mv_id_*`) and prefill (`kernel_mul_mm_id_*`). Test `tests/test_metal_coder_experts` uses 6 real experts per case (ids 0..191 boundaries) from layers covering every gate/down type, against float64 with llama.cpp gguf-py dequantizers. Decode error about 1e-6 of output RMS. The prefill MMA path (>= 32 tokens) stages in half and measures 2.5e-3 to 4e-3 for every type, including the pre-existing IQ2_XXS. Mutations (IQ1_M delta bit, IQ1_M dl2 shift, IQ2_XS scale nibble, decode and prefill) all fail the test.
- Exact BF16 widening in the manifest: BF16 -> F32 for router, compressor, indexer attn_k/proj (59 tensors); BF16 -> F16 for indexer.attn_q_b (8 tensors, verified exact). hc_fn stays F32. Values verified equal to source. Manifest grew to 327 MB. The fork's own F16 copies of these tensors are rounded versions; the Coder keeps original precision.
- Q5_K token embedding needed a `kernel_get_rows_q5_K_f32` (none existed). Q5_K grouped attention output had only Q8_0 kernels; added a dense-quant path.
- First native generation (19-token prompt): coherent, same 64 greedy tokens as llama.cpp 786da85. First-token KL(ref||ds4) 0.00116, same top-10 set.
- Teacher-forced NLL over 2967 tokens (C source + docs): ds4 0.99638, llama.cpp 0.99321 (0.3% apart).
- Long-prompt first-position KL vs llama.cpp is 0.010 to 0.034 (prompts of 1592 to 2939 tokens), about 10x llama.cpp's own prefill-vs-token-by-token KL (0.0023). ds4 `--quality` gives the same, so it is not the half-precision prefill. Cause not identified. Candidates: ds4's deliberate BF16 activation rounding (it emulates the DeepSeek reference), Engram value rounding (ds4 uses exact F32 IQ4_NL dequant), indexer selection. Open.
- Prefill profile at 2.9K: attention output 10.6 s, routed/shared FFN 4.3 s, attention core 1.9 s. Batched group-permute path for Q5_K attention output: 137 -> 323..334 tok/s. KL of batched vs per-row is in the same band as ds4 vs reference; kept, with `DS4_METAL_DISABLE_V41_DENSE_LOW_BATCH=1` as fallback.
- Observation: an early 3K run decoded at 24 tok/s; later runs give 31.7..32.8. Not explained.
- Model-quality note (not engine): asked to review ds4_engram.c, the Coder confidently reported a non-existent off-by-one in the history shift. Quality evaluation (R10) is still to do.

## Open (as of ac4835f)
- Not yet run: `make test`, Metal regression targets, existing Q1/Q2 load-and-generate with this branch's binary, SSD-streaming regression.
- Server/API: model id, tool calls, streaming; cache-identity separation (kvstore) not done.
- DSpark with the Coder: not tested.
- Context ladder beyond 8K, memory accounting beyond the engine's own plan line: not done.
- Prefill still 323 tok/s; the routed MoE prefill for IQ1_M/IQ2_XS uses the generic mm_id kernels, not the Metal 4 tensor (MPP) kernels the Q2 path uses.
- Long-prompt KL gap above.

## 2025-11-28 Regression run (branch cc8f4fe)
- `make -k test`: every built test reported PASS (40 PASS lines, incl. Engram, q4k/mxfp4/iq1s dot, TP transport). The `ds4-tp: big gate completion error` lines are intentional failure injections that report PASS.
- One target fails to compile: `ds4_cpu_test_hooks.o` uses `DS4_SHAPE_GLM52`, which is defined only under `DS4_ENABLE_GLM`. **Pre-existing**: on base 1334aa8 the same target already fails earlier (unguarded PF router calls, which this branch fixed). Not fixed here; out of scope.
- `tests/test_metal_moe_prefill` (existing IQ2_XXS/Q2_K/Q4_K/MXFP4 MoE kernels): all PASS, 0 failures, after the moe.metal additions.
- Not yet run: rewind/session-batch Metal targets, DSpark tests, Q2/Q1 end-to-end with this branch's binary, SSD streaming end-to-end.

## 2025-11-28 API, cache identity, DSpark
- Server: `/v1/models` reports `deepseek-v4.1-flash-1017-gsq-rco-coder`; chat (reasoning separated), streaming (SSE), tool call (`read_file`, finish=tool_calls), usage accounting all work.
- KV cache: the Coder gets model id 7 in cache headers (`ds4_engine_model_id`); V4.1 variant itself unchanged (a variant switch dies on unknown values). Verified: Coder 2.9K prompt cached 2048 tokens, restored from disk after restart in 169 ms; the branch binary on production Q2 refused the Coder file ("replaced incompatible file", 0 cached) and the Coder refused Q2's. Because refusal deletes the other model's file, **each model needs its own --kv-disk-dir**.
- Q2 regression: this branch's server served the production Q2 checkpoint with SSD streaming end to end.
- DSpark: the local `DeepSeek-V4.1-Flash-1017-DSpark-MXFP4.gguf` came from an older converter (no `dspark.target_architecture`, markov tensors named `embed`/`head`). Added: architecture-based V4.1 identification when the marker is absent, and name aliases embed->markov_w1, head->markov_w2. The drafter needs an F16 target embedding; the manifest can now carry `ds4.dspark_token_embd.weight` (F16, 1.3 GB) copied from the Q2 GGUF's original-precision table (`--dspark-embd-from`; checked against the Coder's Q5_K table: rel RMS 0.036). Target's own embedding stays Q5_K.
- DSpark correctness: with `--quality` (exact commits), DSpark output equals plain greedy byte for byte (256 tokens, 2.9K prompt). Default mode warns that batched verify may change float order; its output differs at char 351.
- DSpark speed (2.9K prompt, 256 tokens): plain 33.5 tok/s. DSpark: conf 0.6 (default) 28.4 (accept 75%), 0.8 25.5 (90%), 0.3 18.7 (51%), 0 15.4 (42%). Drafter memory 7.48 GiB. **DSpark is a net loss on the Coder today.** At conf 0 a cycle yields 2.8 tokens but costs about 185 ms (about 6 plain steps): verification of 2..6 rows has no fast small-batch path for IQ1_M/IQ2_XS experts (Q2's path has fused pair kernels). Do not enable by default.

## 2025-11-28 TensorOps experts, context ladder to 1M, preliminary quality
- IQ1_M/IQ2_XS gate/up and IQ1_M/IQ2_XS/IQ2_XXS down on Metal 4 TensorOps mm_id: 32K prefill 567 -> 745 tok/s (a later repeat 707; run-to-run spread about 5%). Expert test unchanged (prefill 2.4e-3..4.0e-3), mutation still caught. Toggle `DS4_METAL_DISABLE_CODER_MM_ID_MPP=1`.
- Tried larger attention-output sub-chunks: 2048 and 4096 rows were slower than 512 (677/675 vs 707 tok/s at 32K). Kept 512; override `DS4_V41_DENSE_LOW_SUB`.
- Stage profile at 32K (with TensorOps): routed/shared FFN 14.7 s, attention core/index 13.8 s, attention output 4.7 s, projections 2.6 s.
- Context ladder (docs/GSQ_RCO_CONTEXT.md, raw docs/data/context_ladder.log): 5/5 retrieval at 7K, 30K, 64K, 132K, 260K, 472K, 861K and **1,027,259 tokens** (ctx 1,048,576; prefill 520 tok/s average, about 33 min; decode 29.2 tok/s; 84.64 GiB planned; process peak footprint 17.1 GB excluding mapped weights).
- Probe estimate was 3.1 chars/token; at large sizes the haystack is 3.37 chars/token (more prose), so targets undershoot.
- Preliminary mastermind eval and the loop-guard finding: docs/GSQ_RCO_QUALITY.md.

## 2025-11-28 Decode and DSpark-verify optimization round
Method: `speed-bench/coder_ab.sh` (alternating A/B, medians), GPU-synced stage timers (`DS4_V41_BATCH_TIMING`, `DS4_V41_DECODE_GPU_TIMING`, `..._DETAIL`; diagnostic only, they inflate wall time), `DS4_METAL_GPU_BUSY_PROFILE`, expert microbench (`DS4_TEST_CODER_BENCH=N tests/test_metal_coder_experts`), dense microbench (`speed-bench/coder_dense_bench`).

Findings:
- Plain decode is GPU-bound: GPU busy about 100% of wall (5.8 s GPU for 5.65 s of 200-token generation). Per-token weight traffic (experts about 2.6 GB incl. shared, attention projections about 3.6 GB, head 0.45 GB) at the measured 200-560 GB/s accounts for the 28-30 ms step. No single kernel dominates; routed experts are about 8.5 ms of it.
- 6-row DSpark verify step: 183 ms (hc+proj 33, attention+output 76, moe+tail 68, head 6) vs 29.7 ms single step, i.e. almost no amortization. Per-row attention is inherent (each row has its own position); experts scale with distinct experts touched.
- Expert microbench (6 real experts, may be partly cache-resident): IQ1_M 189 GB/s, IQ2_XS 270-300, IQ2_XXS (existing kernel) 309.

Kept:
- IQ1_M decode kernel restructured after llama.cpp (nibble grid iq1s_grid_gpu, delta folded into input sums): microbench 189 -> 213 GB/s, errors unchanged (1e-6).
- Grouped Q5_K attention output: the 8 per-group matvecs as one dispatch (existing tuned kernel, groups as tokens): byte-identical output, decode median +2.9% (31.83 vs 30.93, 3 pairs).
- Verify rows: Coder attention output batched across rows; F32 small batches as one matmul (both off under --quality). Verify step attention+output 76 -> 63 ms.
- End to end vs deployed 392b0be (3 alternating pairs, 2.9K prompt): decode 34.52/32.19/31.48 vs 34.29/31.57/30.83 (+1-2%), prefill within noise.

Rejected (measured, reverted):
- Fused HC block-input kernel with F32 mixer weights: 33.75 vs 33.94 tok/s (no gain).
- IQ1_M / IQ2_XS with 4 rows per SIMD group: 184-203 vs 213 GB/s.
- Balanced short-row Q5_K matvec for attn_q_b (1280-wide): 383 vs 431 GB/s.
- Larger attention-output sub-chunks in prefill (earlier): slower.

DSpark remains a net loss (conf 0.6: 24.5 tok/s vs about 32 plain). Making it pay needs verify-specific work: experts that read each distinct expert once across rows and attention for several rows of one session in one pass. Not started.

Thermal: six consecutive 256-token runs drift from 34.3 to 30.8 tok/s decode (about 10%); single-run numbers carry that error.

## 2025-11-28 DSpark verify: expert grouping, and why DSpark stays off
- Expert overlap in 6-token windows (160 decoded tokens, all layers; `DS4_V41_ROUTE_LOG`): 20.6 distinct experts of 36 (token, expert) pairs (57%); 2-token windows 80%, 4-token 65%.
- Added a small-batch (2..8 tokens) routed-MoE path grouped by expert (`kernel_ds4_grp_*`, map0 lists, one simdgroup per expert row pair serving every routed token; decode-once-then-FMA). Correct against the float64 reference (about 1e-6), mutation-checked, off under --quality, `DS4_METAL_DISABLE_CODER_GROUPED_MOE=1` to disable.
- Measured: 5-token batch where all tokens share the same 6 experts (best case): 0.95 -> 0.71 ms per layer, still 3.5x one token (0.20 ms). The batched expert work is limited by dequantization and FMA issue (about 20% of FP32 peak), not by weight bandwidth, so reading each expert once buys little. Matrix-unit (simdgroup MMA) small-N kernels would be the next step.
- Verify step (6 rows, synced timers): hc+proj 33 ms, attention+output 62, moe_batch 65 (router + shared expert + routed), head 6. Grouping did not move the synced moe+tail figure measurably.
- DSpark end to end (2.9K prompt, 256 tokens, --dspark default confidence): grouped 23.0/22.8 tok/s vs ungrouped 22.4/22.5, plain decode 33-35 tok/s in the same session. Acceptance 79% vs 75% (rounding changes accepted drafts).
- Break-even estimate: with about 2.9 tokens per 6-row cycle and about 20 ms drafting, the 6-row verify must fall below about 70 ms; it is about 170 ms. That needs every part of the verify step 2.4x faster, including per-row attention, which would need a rollback-safe batched attention path. **DSpark stays off for the Coder.**

## 2025-11-28 Expert kernel rewrite round (decode)
Reference point measured the same day: llama.cpp 786da85 `llama-bench` on this M5 Max and checkpoint: tg128 35.65 +/- 0.90 tok/s, pp512 428, pp2048 372. ds4: 32-35 decode, 380-430 prefill at 2.9K. The engines are at parity.

Cold-cache expert microbench (`DS4_TEST_CODER_COLD=N`: all 192 slots filled, rotating expert ids, about 1.5 GB of weights): same numbers as the warm bench, so the expert kernels are not memory-bound; they are limited by their own structure.

Tried, per expert layer (6 experts, gate+up+down), ms:
- Generic five dispatches (gate, up, swiglu, down, sum): 0.218 / 0.210 / 0.182 / 0.192 (IQ1_M, IQ2_XS+IQ1_M, IQ2_XXS+IQ2_XS, IQ2_XS+IQ2_XXS).
- Fused two dispatches (K1 gate+up+SwiGLU, K2 down+sum over slots): 0.201-0.209 / 0.189 / 0.166 / 0.165. Split: IQ1_M K1 0.12 ms for 31 MB (about 260 GB/s), K2 0.09 ms for 15.5 MB (about 170 GB/s).
- K1 with input staged in threadgroup memory (2x4, 2x8, 4x4): no gain or slower. Rejected.
- K1 with the IQ1_M grid in threadgroup memory: about 3%. Rejected.
- K2 with one simdgroup per slot: IQ1_M down 0.094 -> 0.085-0.089; others within noise.
- End to end (alternating A/B, 3 pairs): generic 31.71 vs fused 31.57 tok/s; fused vs fused+parallel-down 31.85 vs 32.33. No measurable gain.
Kept as opt-in only: `DS4_METAL_CODER_FUSED_ONE=1` (+ `DS4_CODER_ONE_DOWN_PAR=2|4`, `DS4_CODER_ONE_NR0=2|4`). Correct against the float64 reference.

Why kernel rewrites cannot reach about 60 tok/s here: the 29 ms token is spread over experts (about 8 ms), attention projections and output (Q5_K, about 3.6 GB/token), shared experts, HC, attention core, head. 60 tok/s needs a 16.7 ms token, i.e. every one of these at about 400 GB/s or more at once; today they run at 200-560 GB/s and llama.cpp lands at the same total. A 10% gain on a third of the token is about 3%, below run-to-run noise (about 5% plus about 10% thermal drift over sustained runs).
## 2025-11-28 Kernel redesign round: from bandwidth roofline to ALU cost per weight
Roofline (`speed-bench/metal_bw.m`, 4 GiB streaming read): 470-500 GB/s with float4 loads, about 555 GB/s with four uint4 loads in flight. Per-token weight traffic (manifest, 6 of 192 experts): routed experts 2.06 GB, dense and head 5.63 GB, about 7.7 GB in total, so the bandwidth floor is about 14 ms per token (about 72 tok/s). The session started at about 29 ms.
Finding: the quantized matvecs were ALU-bound, not memory-bound. With the dot math stubbed out (same loads), the expert layer streamed 440-477 GB/s against 228-347 GB/s with the math, and Q5_K attn_q_b 478 GB/s against 355 GB/s. The per-weight shift, mask, convert and FMA chain cost more than the bytes.
Kept (each A/B'd end to end on the 2.9K prompt, alternating pairs):
- Expert dots vectorized (`ds4_grp_iq1_m/iq2_xs/iq2_xxs::dot`): IQ1_M nibbles masked four at a time and widened uchar4 -> float4. IQ2 signs applied as packed byte negation from a 128-entry byte-mask table (`ds4_metal_ksigns_mask8`; grid bytes are 8..43, so `(g ^ m) + (m & 0x01010101)` cannot carry), then char4 -> float4. The fused two-dispatch path is now the default, with parallel down (`DS4_CODER_ONE_DOWN_PAR=2`). Cold per-layer ms, generic -> new: 0.219/0.213/0.186/0.197 -> 0.159/0.154/0.149/0.157. End to end 31.43 -> 33.64 tok/s. Disable with `DS4_METAL_DISABLE_CODER_FUSED_ONE=1`.
- Dense Q5_K matvec `kernel_ds4_q5_K_mv_f32_r2`: the same lane layout as `kernel_glm_q5_K_down_f32`, with the 5-bit values assembled in packed bytes (`(q & 0x0f0f0f0f) | (((qh >> bit) & 0x01010101) << 4)`), uint2 weight loads and float4 input loads. It serves both the single-token and grouped paths. Cold GB/s: attn_q_b 355 -> 428, attn_out_b 454 -> 486, shexp gate 360 -> 412, shexp down 300 -> 378, head 540 -> 548. Checksums match to 1e-8 relative. End to end 35.28 -> 38.14 tok/s. Old kernel: `DS4_Q5_MV_NR0=0`.
- bf16 output rounding folded into that kernel's store for `ds41_matmul(..., round)` on Q5_K (same bit ops as `dsv41_bf16`). This removes about 5 dispatches per layer. 32.93 -> 34.45 tok/s. Disable with `DS4_METAL_DISABLE_Q5_BF16_FUSE=1`.
- Combined, session start vs now (5 alternating pairs): **32.84 -> 37.77 tok/s decode (+15%)**, prefill 389 vs 393 (unchanged). Short prompt: about 42.7 tok/s.
Opt-in (correct, no end-to-end gain):
- `DS4_CODER_ONE_DOWN_BAL=1|2`: lane-balanced down, 8 lanes per row group, so the 72-block rows leave no tail lanes. 3-6% per layer in the microbench, neutral end to end (36.23 vs 36.44).
- `DS4_METAL_V41_Q5_SHARED_FUSE=1`: shared expert gate, up, bf16, SwiGLU and bf16 in one dispatch, bit-identical. Neutral (38.04 vs 37.65), because the shared expert already overlaps the routed experts in the concurrent FFN encoder.
Rejected: IQ2 sign via uint4 shift/XOR of float bits (slower than the select form), and the select form itself (superseded by the byte negation). NR0=4/8 for Q5_K: neither won across shapes.
Correctness: the expert test passes with errors unchanged (about 1e-6 vs the float64 reference). Mutations in the new IQ1_M and IQ2 dots are caught (decode_err 0.08-3.8). Greedy output on a short prompt is byte-identical to the old kernels. On the 2.9K review prompt it diverges at char 360 on a near-tie token ("syntactically a labeled" vs "a labeled"), the expected effect of a different float summation order. Both continuations are coherent.
Tools: `speed-bench/coder_dense_bench` gained `DS4_DENSE_COLD=1` (rotates over 1 GiB of copies) and output checksums. `DS4_METAL_ENCODER_TIMELINE=FILE` gives per-dispatch GPU time. In-graph per layer: attn_q_b about 65-90 us, attn_out_a about 55, attn_out_b about 71, expert K1 about 105-110, K2 about 62-76, q_a+kv Q8_0 about 22-35. Timeline mode serializes the concurrent FFN encoder, so overlapping kernels look longer there than they are.
Where the rest goes (about 26 ms at 2.9K context vs the 14 ms floor): Q5_K now runs near what its access pattern allows (the stubbed kernel reaches only about 470 GB/s, short of the 555 roofline). The experts remain partly ALU-bound (IQ1_M K1 about 295 GB/s). There are also about 1500 dispatches per token, mostly small (norms, HC, rounding, RoPE, router). Closing more of the gap needs fewer, larger dispatches (fusing the per-layer small-kernel chains) or a different weight layout for wider loads; both are larger changes than these kernel swaps.
## 2025-11-28 Follow-up: dispatch count, DSpark verify kernels
- The remaining decode bf16 rounding passes were folded into their producers: the attn_q_b row slice, grouped attn_output_a, the shared SwiGLU (`kernel_swiglu_flat_bf16_f32`), and a redundant re-round before attn_output_b. Dispatches fell from 1451 to 1291 per token, with output bit-identical on both test prompts. The gain was +0.9% (7 pairs). Small dispatches are cheaper than an artificial probe suggested: 4 extra dependent dispatches per rounding pass cost 3 ms per token, but removing the passes themselves gains little, because they mostly overlap the tails of larger kernels.
- Context dependence of plain decode is small: 39.95 tok/s at 29.5K tokens and 37.97 at 131.8K (prefill about 742 tok/s).
- DSpark verify (2..8 rows):
  - `kernel_ds4_q5_K_mt_f32_r2` replaces `mul_mv_ext` for Q5_K. It decodes each lane's weights once and applies them to every row, 2.0-2.6x faster (`speed-bench/q5_mt_check`; it agrees with the single-token kernel to the same tolerance as the old kernel).
  - Grouped-expert dequant widened uchar4/char4 (mutations caught by the batch test).
  - DSpark: 26.4 -> 34.1 tok/s on the 2.9K prompt. Plain decode is 38-39.5, so **DSpark stays off**.
  - Rejected: decoding both rows before the token loop, and a compile-time token count. Both spilled registers and ran 1.4-3x slower.
  - Verify experts already stream 200-285 GB/s over the union of distinct experts (about 3.4x one token's bytes), so the batch cost is inherent to the routing.
- Plain decode now: 37.8-39.5 tok/s at 2.9K context (session start 31.4).
## 2025-11-28 Dispatch fusion (option 2): measured and mostly closed
- One-dispatch HC block input for the Coder's F32 `hc_fn` (`kernel_dsv41_hc_block_input_f32`, the existing fused kernel templated on the weight type). It replaces rms_norm, the F32 matvec and split/sum/norm. Output is bit-identical, dispatches fell from 1284 to 1131 per token, and decode gained +1.2% (7 pairs). Kept; `DS4_METAL_DISABLE_V41_HC_INPUT_F32=1` disables it.
- Finding: the Coder never used the concurrent FFN encoder. It requires MXFP4 experts and Q8_0 shared weights, so the earlier note that "the shared expert overlaps the routed experts" was wrong for this model. I added a generic overlap section (`ds4_gpu_section_*`: a concurrent encoder that barriers every dispatch unless it is marked independent). The Coder FFN used it to run router logits | shared gate | shared up, then router_one | SwiGLU. Output was bit-identical but the gain was neutral (38.39 vs 38.25), so it is opt-in (`DS4_METAL_OVERLAP_SECTION=1`).
- Measuring the real cost per kernel class (normal run, not timeline mode):
  - `DS4_METAL_SKIP_KERNELS=sub,...` drops dispatches. This is invalid for anything upstream of the router: garbage activations change routing and make expert reads cheaper.
  - `DS4_METAL_DUP_KERNELS=sub,...` dispatches idempotent kernels twice, so values and routing stay the same. It underestimates streaming kernels because the second pass partly hits the system-level cache.
  - Results at about 25 ms per token: Q5_K dense 8.1 (dup) to 10.7 (skip) ms; routed experts 4.5 (dup: K1 3.3, K2 1.2) to 6.1 (skip); flash attention about 0.7; HC block input, router, Q8_0 q_a/kv and every other small kernel within noise individually. All small kernels together (about 800 dispatches): about 1-2.5 ms.
- Rejected: a chunk-parallel F32 HC block input (160 column chunks instead of 12 row-pair threadgroups). It was slower end to end (37.85 vs 38.32) and not bit-identical. The HC block input never was the 4 ms the skip ablation suggested.
- Conclusion: merging small kernels can recover at most about 1-2 ms, and the two merges tried gained nothing. The token time sits in the Q5_K dense matvecs (4.9 GB at about 470 GB/s against the 555 GB/s roofline) and the routed experts (2.06 GB at about 300 GB/s, partly ALU-bound).
## 2025-11-28 Routing replay and an accurate decode time budget
- `DS4_V41_ROUTE_REPLAY=FILE` replays a `DS4_V41_ROUTE_LOG` capture. After the router, each decode layer's selected ids are overwritten on the GPU. Replaying a run's own routes reproduces its output byte for byte, and altered routes change it, so the override is effective. With routing fixed, `DS4_METAL_SKIP_KERNELS` ablations measure the same expert traffic as the baseline.
- `ds4_gpu_tensor_copy` now uses an in-encoder compute copy (`kernel_ds4_copy_u32`) for aligned spans: 45 -> 0 blits per token, output identical, about 0.2-0.3 ms. `DS4_METAL_BLIT_TENSOR_COPY=1` restores the blit.
- Budget, 2.9K prompt, 128 tokens, routes replayed, each class skipped against an interleaved baseline. The machine was running about 15% slow that session (about 28.5 ms per token, WindowServer busy after a GUI restart), so read the shares, not the absolutes:
  - Q5_K dense: 13.5 ms (47%, about 363 GB/s effective)
  - Expert K1 (gate+up): 5.6 ms (20%, about 245 GB/s)
  - Expert K2 (down): 3.7 ms (13%, about 186 GB/s)
  - All small kernels: 2.1 ms
  - Flash attention: 1.8 ms
  - HC block input: 1.6 ms
  - Q8_0 q_a/kv: 1.2 ms
  - Router: 0.6 ms
  - Everything skipped: 1.56 ms (CPU, sampling, gaps)
  - Skipping hc_expand4 aborts the run (not measured).
- The weakest stage per byte is K2, the expert down projection, followed by K1. Q5_K holds the largest absolute share.
## 2025-11-28 Outside-review follow-up: DSpark verify on the matrix units, Q5_K repack
Step 2, DSpark verify (2-8 rows):
- TensorOps tiles for Q5_K (`kernel_mul_mm_q5_K_f32_nax_direct_rhs_n8/_n16`). Time is flat in the row count but limited by out_dim/64 threadgroups, so the tiles win only on wide outputs.
- Register-dequant cooperative-tensor kernel (`kernel_ds4_q5_K_coop_mt`). `speed-bench/coop_layout_probe` shows each lane holds runs of 4 consecutive K for fixed rows, so one `qs` word and one `qh` word decode straight into the right-input cooperative tensor with no threadgroup staging. KS=4 splits K over the 4 simdgroups of a threadgroup and reduces through threadgroup memory.
  - At 6 rows vs the previous default: 5120x2304 0.077 -> 0.036 ms, 8192x5120 0.157 -> 0.107, q_b 0.105 -> 0.090, head 1.585 -> 1.418.
  - Default for 4-8 rows, off under --quality. Relative RMS is 1.7-3.1e-4 (half weights, as prefill).
- Grouped verify MoE: active-expert grid compaction (rows*6 grid slices instead of 192; bit-identical, +0.9%) and a one-token path for experts with a single routed token (+2.1%). A new mixed-routing case in `test_metal_coder_experts` covers it; a mutation fails it.
- DSpark now: 36-38 tok/s against plain 39-42 tok/s in alternating runs (it was 26 at the start of this work). It stays off.
  - Stats on the 2.9K prompt: about 1 draft proposed per cycle (confidence 0.6), so verify is mostly 2-3 rows. A verify cycle costs about 63 ms for about 2.5 committed tokens.
  - Synced 2-row step: hc+proj 16, attn+out 22, moe 29 (+16 tail), head 1 ms.
  - The remaining cost is per-row work in the verify graph (attention, HC, MoE dispatch structure), not weight reads.
Step 3, lossless Q5_K repack (lane-packed block: meta | per-lane qs | qh, same 176 bytes):
- `kernel_ds4_q5p_K_mv_f32` on repacked synthetic weights gave identical checksums but no bandwidth gain. Cold GB/s, current vs packed: q_b 408-415 vs 379-415, out_b 488-502 vs 465-482, shared gate 387-415 vs 406-421, shared down 362-375 vs 324-357, head 548-552 vs 545-548.
- The load instruction count within a block is not the limit. The head (129280 rows) already reaches 548 GB/s; the 5-12 MB matrices lose to per-dispatch ramp-up and drain. Not plumbed into the engine; the experiment was reverted.
Step 4, IQ1_M activation lookup tables for expert K1 (gate+up):
- Factorized base-3 tables: each IQ1_M grid entry maps to two 4-weight codes (0..80) through a 2048-entry code table generated from the grid. Per 256-column block a threadgroup builds the 81 ternary dot products for each of the 64 four-activation chunks (20.7 KB of threadgroup memory), shared by gate, up and 64-576 rows. A second kernel reduces the 20 column-block partials and applies SwiGLU.
- Correct: batch and mixed-routing errors about 1.2-1.5e-6.
- Slower: IQ1_M layer 0.181 ms at every row-reuse setting (64, 256, 576 rows per table) vs 0.159-0.174 ms for the vectorized kernel. The cost is in the divergent table lookups and the partial round trip, not the table build. Not kept; the experiment was reverted.
Outcome of the outside-review list:
- (1) Routing replay and time budget: kept as tooling.
- (2) Matrix-unit verify: cooperative Q5_K, grid compaction and the one-token grouped path are kept (DSpark 26 -> 36-38 tok/s over this work), but DSpark still trails plain decode by about 10%.
- (3) The Q5_K repack and (4) the IQ1_M lookup tables measured no gain.
- Plain decode is unchanged by this round at about 39-42 tok/s. Its time is in Q5_K (about 47%) and the experts (about 33%), both near the limits of their current access patterns for these matrix sizes.
## 2025-11-28 DSpark verify restructure: batched attention probe (negative)
- Verify rows are copies of the session graph at consecutive positions, attended one by one with the decode attention kernels. Commit restores rejected rows' raw KV windows and the compressor pool state from per-row snapshots, which `ds41_attention_publish` takes under `verify_prefix`. The batched (prefill) path keeps only the final pool state, so using it for verify would need per-row pool snapshots.
- Timing probe before doing that work: verify rows forced through `ds41_attention_batch`, with the Coder's batched output projection. DSpark fell from 34.2-37.1 to 31.7-32.0 tok/s; verify time per run rose from 4.6-5.0 s to 5.7 s. The batched path stages up to 127 previous KV rows into `raw_prefill` and uses kernels sized for long prefill, so at 2-3 rows it costs more than per-row decode attention. Reverted.
- DSpark economics on the 2.9K prompt, confidence 0.6:
  - 140 cycles for 256 tokens; 64 cycles without a draft.
  - Draft lengths 1:30, 2:30, 3:10, 4:1, 5:5, so 225 verified rows in 76 verify cycles.
  - Verify costs about 21 ms per row against about 25 ms per plain token. The dense weights are already shared across rows; experts (union of routes), F32 HC mixers, Q8_0 rows and attention each grow almost linearly with rows.
  - Drafting costs about 8.8 ms per draft.
  - Even an ideal 2-row verify (1.2x a decode step) gives about 1.83 tokens per (30 + 8.8) ms, about 47 tok/s, against 39-42 plain. The ceiling is set by about one surviving draft per cycle plus the drafter's cost.
## 2025-11-28 Phase 2: small-N verification, K2, speculation policy
### A. Verify critical path (timeline of a DSpark run; verify batches separated from plain decode)
- Cycle accounting on the 2.9K review prompt: 140 cycles for 256 tokens.
  - 76 verify cycles commit 192 tokens in 4.82 s of verify plus 0.67 s of drafting: 35 tok/s inside verify cycles.
  - 64 cycles run without a draft and commit 64 tokens in 1.67 s: 38 tok/s.
  - Total 36.1 tok/s. The "63 ms for 2.5 tokens" figure excluded drafting (8.8 ms per draft) and the no-draft cycles.
- Per verified row against per plain token (timeline ms, ratio):
  - Q5_K 7.7 vs 14.4 (0.54); experts 6.7 vs 7.3 (0.92); attention 2.1 vs 2.2 (0.95).
  - Copies, rounding and norms 3.4 vs 2.7 (1.27); F32/HC 3.0 vs 2.3 (1.34); Q8_0 1.9 vs 0.9 (2.10).
  - The verify graph's glue cost more per row than decode's fused kernels.
  - The single-row Q8_0 matvecs in verify batches belong to the drafter (`ds41_dspark_attention_output`), which shares the command buffer.
### B. Verify graph
- B1, batched HC (kept):
  - Verify rows used a 3-6 threadgroup batched F32 matvec for the 24x20480 mixers (44-91 us per call).
  - They now use the decode kernel `kernel_dsv41_hc_block_input_f32` with rows/pre_stride, bit-identical to one-token decode. HC per row 1.34x -> 0.65x of decode.
  - DSpark 32.43 -> 33.32 tok/s. Gate: DSpark --quality == plain --quality.
- Q5_K at 3 rows: q_b-sized outputs use the cooperative kernel (0.112 -> 0.089 ms per call), +0.5%. At 2 rows the f32 kernel stays fastest on every shape.
- B2, multi-position attention: not built.
  - Verify attention is already 0.95x per row and attention is about 6% of a token.
  - Each row's compressed-KV selection comes from its own indexer pick, so shared reads would cover only the 128-row raw window.
  - The earlier probe of the batched prefill attention for verify was slower (34-37 -> 32 tok/s).
- B3, expert union: in place (active-expert compaction, one-token path).
- B4, state: unchanged mechanism (per-row raw-window and pool snapshots, prefix commit). Every change in this phase passes DSpark --quality == plain --quality on the review prompt, which includes rejections at several depths.
### C. K2 expert down projection
- Cold, per layer (6 experts): K2 0.064-0.073 ms (IQ1_M about 238 GB/s, IQ2_XS about 300, IQ2_XXS about 253), K1 0.090-0.110 ms.
- With the dot math stubbed (same loads) K2 takes 0.032-0.051 ms. At most about 1.2 ms per token is recoverable from its arithmetic.
- Separate per-expert outputs already exist in the slot-parallel kernel (one simdgroup per expert, threadgroup reduction). The earlier row-count, lane-balance and 4-lane variants were neutral end to end.
- Kept instead, overlap plan 2 (on by default):
  - The memory-bound shared expert runs beside the ALU-bound router selection and routed K2: L0 logits; L1 router_one | fused shared gate/up/SwiGLU; L2 K1; L3 K2 | shared down.
  - Bit-identical; plain decode 38.09 -> 38.50 (+1.1%, 6 pairs). `DS4_METAL_DISABLE_OVERLAP_SECTION=1`.
### D. Speculation policy (confidence sweep and scheduler)

| Prompt | Plain | conf 0.3 | 0.5 | 0.6 | 0.7 | 0.85 |
|---|---|---|---|---|---|---|
| Code review | 41.3 | 33.0 | 36.2 | 38.7 | 38.6 | 38.6 |
| Code generation | 41.9 | 39.0 | 45.5 | 46.2 | 42.8 | 45.1 |
| JSON tool calls | 41.8 | 51.0 | 51.5 | 52.3 | 52.6 | 49.9 |

- Alternating A/B at the default 0.6, plain vs DSpark: generation 41.92 vs 46.65 (+11%), JSON 41.38 vs 51.67 (+25%), review 39.68 vs 38.02 (-4%).
- Scheduler threshold (`DS4_DSPARK_SCHEDULER_MIN_AVG_MILLI` 1500-3000) and pause length (`DS4_DSPARK_SCHEDULER_SKIP` 2-24) did not beat the defaults on any prompt.
- Floor with speculation almost fully paused: 38.75 vs 39.6 plain (about 2.3% DSpark-mode overhead). Prose cannot do better than that floor.
- Defaults are unchanged. DSpark at confidence 0.6 is a net win for code generation and tool-call traffic and about 3-4% slower on prose.
### E. Gates
- Tests: test_engram, test_deepseek41_gguf, test_metal_coder_experts (including mixed routing) pass.
- Coder greedy output identical to the previous commit on both test prompts.
- V4.1 Q2 (IQ2_XXS/Q2_K, SSD streaming) output byte-identical between deployed 392b0be and this branch.
- Context: 5/5 retrieval at 29.5K (prefill 728, decode 39.8 tok/s) and 131.8K (prefill 732, decode 38.4).
## 2025-11-28 Project Apple10: M5 Max-only capabilities, measured
### Phase 0, capability audit
- Hardware and OS: macOS 27.2.1, SDK 27.2, Metal compiler 32023.922. M5 Max, 40-core GPU, 18 CPU cores (6 P + 12 E), 128 GB. CPU features: SME, SME2, SME2p1, BF16, I8MM, DotProd.
- MetalPerformancePrimitives matmul2d operand types:
  - half/bfloat/float/int8/uint8 in all the documented combinations.
  - Under `-std=metal4.1`, uint2b/int2b, uint4b/int4b, fp4 e2m1, fp8 e4m3/e5m2 (mostly against half/bfloat, int8 x int2/int4 -> int32).
  - Cooperative-tensor "v2" entry points for i2/ui2.
- Host MTLTensor types: Int2/UInt2/Int4/UInt4/FP8/FP4 (macOS 27). The packed types need the first dimension to be a multiple of 32 and 128-byte strides.
- Multi-plane tensors: the only scale plane allowed is UE8M0 (power-of-two) with 32-element blocks. Q5_K/IQ scales are not powers of two, so blockwise scaling cannot carry them exactly.
- A packed `tensor<device uint2b_format, ...>` cannot be built from a raw device pointer in MSL; it needs a host MTLTensor.
### Decisive measurement: matrix units for single-token decode
- `speed-bench/apple10/gemv_ceiling`: one-vector matvec over 65536-row matrices (far above cache), native operands, no dequantization. Checksums equal between the two paths.

| Weights, K | SIMD | MPP matmul2d (8x32 tiles, one useful column) |
|---|---|---|
| half, 5120 | 581 GB/s | 425 |
| half, 2304 | 545 | 249 |
| half, 8192 | 589 | 392 |
| int8, 5120 | 583 | 400 |
| int8, 2304 | 573 | 401 |
| int8, 8192 | 585 | 381 |

- In the engine at 1 row, the cooperative Q5_K kernel runs 1.7-2x slower than the SIMD kernel on every shape (q_b 0.12 vs 0.066 ms, head 1.4-1.5 vs 0.85 ms).
- Conclusion: Phases 2-4 (native INT2 IQ1_M, INT8 IQ2, integer Q5_K on TensorOps) cannot beat SIMD for plain decode on this chip. Even native operands read straight from memory, with no codebook expansion and no per-group scales, stream at about 70% of what SIMD reaches. The matrix units pay off only with several activation columns (DSpark verify, prefill), where they are already used.
### Phase 5, Metal 4 runtime
- GPU busy time per decode token 25.85 ms vs 25.23 ms wall (overlapping command buffers): the GPU is never idle and CPU encoding and submission are hidden.
- Argument tables, residency sets and indirect command buffers lower CPU cost, which is not on the critical path. The GPU-side dispatch drain was already measured (about 1-2.5 ms in total; merging and overlapping neutral). Not prototyped.
### Phase 7, model-free and hybrid speculation
- Offline simulation over captured greedy outputs (plain 25.2 ms per token, each extra verify row 19.5 ms): prompt lookup alone gains only on code edits (39.7 -> 45.9 tok/s estimated, 92% acceptance); review, generation and JSON lose or tie.
- Hybrid in the DSpark loop (`ds41_pld_propose`): a 4-gram match with a matching run of at least `DS4_DSPARK_PLD_MIN_RUN` tokens (default 24) replaces the neural draft for that cycle. Greedy only; verify, commit and rollback unchanged.

| Workload | Plain | DSpark | Hybrid |
|---|---|---|---|
| Code edit (Python file, add type hints) | 38-41 | 47.5-52.9 | **56.3-57.4** |
| JSON tool calls | 39-40 | 49-50 | 49.4 (no lookup cycles) |
| Code generation | 38-39 | 42-43 | 43.4 |
| Code review | 36-37 | 34.5-35.5 | 35.4 |

  - Without run gating, a 4-gram match drafted on JSON key repeats and lost 11% there.
- Gates: plain output identical to the previous commit; DSpark --quality == plain --quality; expert test passes.
### Not done / open
- Phase 1, the long-context KL investigation, is not started.
- The functional 1M-context gate is not re-run: the run was stopped when the machine fell to battery, so it produced no result.
- Production is stopped (owner's request) and still on 392b0be.

## 2025-11-28 Remaining speedups: items 3-6 (nothing kept)
Measured on AC power with an idle desktop (plain decode 40-42 tok/s on prompt2). Patches for the rejected experiments are kept outside the repo.
### Item 3, drafter forward
- On JSON, proposal is about 450 ms of 4.5 s speculative time and verify about 4.0 s, so the drafter caps item 3 at about 10%.
- Per draft: seed 0.77, embed 0.21, stages 4.55, head 1.66 ms. The 5-row Q5_K head runs at 274 GB/s (1.33 ms; one row 0.68 ms).
- Rejected: a decode-once Q8_0 kernel for 2-8 rows (stages 4.55 -> 4.56-5.6 ms, verify slower, also after unrolling); batched drafter attention output and a GPU-resident Markov chain (both neutral).
### Item 4, adaptive confidence
- Confidence sweep 0.4-0.8 (two runs each): 0.6 (the Metal default) is best or within noise on edit, generation and JSON; the best per-prompt choice gains about 1-2% on JSON only. No controller built.
- Longer scheduler pauses (`DS4_DSPARK_SCHEDULER_NO_DRAFT_SKIP` 6/10, `DS4_DSPARK_SCHEDULER_SKIP` 6) do not bring review up to plain (35.7-37.6 vs 39) and move the code prompts either way.
- The scheduler keeps timing-based decisions opt-in for reproducible greedy output; any controller should be count-based.
### Item 5, DSpark-mode overhead without drafting
- With drafting paused, decode is 40.2 vs 40.5 tok/s plain (medians of three, about 0.7%, within noise). The per-token capture is nine small dispatches. The earlier 2.3% no longer reproduces.
- Review loses to plain because 59 of 133 cycles ran the drafter and drafted nothing, and the rest accepted 0.93 tokens per cycle.
### Item 6, verify cost
- A 6-row verify is about 80 ms (3.3 plain steps). Per layer the grouped routed MoE takes about 540 us (gate/up) + 380 us (down), about 40 ms per verify.
- 36 (token, expert) pairs hit 21.1 distinct experts on average (1.71 tokens per expert; from `DS4_V41_ROUTE_LOG` over plain decode).
- The grouped kernels do not respond to rows per simdgroup (1/2/4/8), simdgroups per threadgroup (2/4/8), the IQ1_M grid in threadgroup memory, activation addresses, accumulator size, computing one token per expert, unrolling, two wide fake loads instead of six small ones, or software-pipelined loads.
- `speed-bench/apple10/scatter_bw.m`: expert-sized chunks scattered over the mmapped model read at 579 GB/s, so placement and TLB are not the limit.
- Wall-clock (`DS4_TEST_CODER_BENCH`): the single-token IQ1_M decode kernel reads about 209 GB/s even with cache-hot weights; one grouped expert with 5 tokens costs 78 us for gate/up.
- Conclusion: verify MoE costs distinct experts times the per-expert IQ unpack cost, the same arithmetic limit as plain decode. Extra tokens per expert are nearly free. Only a cheaper IQ unpack (shared with plain decode) or fewer distinct experts would lower it.
- `xctrace` cannot select a GPU counter profile from the command line (only "RT Unit Active" is recorded); limiter counters need the Instruments GUI.
### Item 1 follow-up: cheaper IQ unpack (kept for IQ1_M)
- Ceiling (unpack replaced by a fake; loads kept), cold weights, `DS4_TEST_CODER_COLD`: all-IQ1_M layer 0.159 -> 0.094 ms; IQ2 layers 0.147 -> 0.115 ms.
- Kept: IQ1_M grid read from `metal/iq1s_grid_h4.metal` (generated from `ds4_metal_iq1s_grid_gpu`; each entry as two half4 of the nibble values 0/1/2), so the dot uses half operands instead of masking and int->float conversion. `DS4_METAL_DISABLE_IQ1_H4=1` restores the nibble path.
  - All-IQ1_M layer 0.157 -> 0.129 ms (-18%). Plain decode 39.48 -> 40.31 tok/s (+2.1%, 6 alternating pairs). DSpark JSON 49.20 -> 53.52 tok/s (5 pairs); same output text, verify per cycle 85.5 -> 81.3 ms.
  - Not bit-identical outside `--quality`: same products, but fast-math rounds the sums differently; prompt2 plain output diverges at about token 80 into an equivalent sentence. Expert errors against the float64 reference are equal or lower. `--quality` output unchanged.
- Rejected: the same idea for IQ2_XXS/IQ2_XS (half magnitude and sign tables): 0.147 -> 0.166 ms, slower than the packed integer sign trick.
- IQ2_XXS/IQ2_XS dot, also rejected (cold per-layer timing, within noise or slower): char->half conversion before the float multiply; float4 accumulation with one horizontal sum per 32 weights. Ablations: replacing the sign-mask lookup or the grid lookup with arithmetic changes nothing, so the tables are not the cost; the remaining cost is per-element conversion and multiply-add.
- An Instruments limiter capture was not obtained (counter sets are not selectable from `xctrace`, and the GUI setting was not found).
### Longer prompt-lookup drafts (kept)
- On code edits every cycle was 100% accepted and capped at 5 drafted tokens. Verify blocks now hold up to 8 rows (`DS41_VERIFY_ROWS`, the batched step's `DS4_TP_BATCH_MAX_ROWS`); neural drafts stay at 5, prompt-lookup drafts run to 7 (`DS4_DSPARK_PLD_MAX`, 1-7; 5 restores the old cap).
- Edit: 63.85/60.06 -> 68.56/63.50 tok/s in two paired runs; alternating A/B (4 pairs, machine partly on battery) 48.39 -> 51.65 (+6.7%). JSON 41.68 -> 41.84, generation 38.86 -> 38.89 (unchanged). Output identical to plain decode on edit. 16-row blocks fail in the batched step (8-row limit).
- Re-tested combination: batched drafter attention output with the GPU Markov chain, both on: edit 57.74 -> 57.88, JSON 49.66 -> 50.03 (noise); not kept.
### Verify dense projections: grouped attention output in one dispatch (kept)
- Verify timeline (DSpark JSON, 23 cycles): attention runs per row (flash vec, rope, rope_quantize, pad, reduce about 5 x 43 dispatches per cycle), but duplicating those kernels (`DS4_METAL_DUP_KERNELS`, output unchanged) adds less than the run-to-run noise. Duplicating `q5_K_coop_mt_ks4` adds 14-19 ms per cycle (about 20% of verify).
- The Coder verify path ran the grouped attention output projection (`ds41_attention_low_dense_batch`) as eight 4096 -> 1024 Q5_K matmuls per layer, 64 threadgroups each. The cooperative kernel now takes groups on grid y (weight rows, input rows and outputs offset by group); one dispatch covers all eight. `DS4_METAL_DISABLE_V41_GROUPED_LOW=1` restores the loop.
- Bit-identical output. Verify per cycle 82.6/79.6 -> 75.6/76.9 ms. Alternating A/B (4 pairs): JSON 48.62 -> 50.79 (+4.5%), generation 40.08 -> 40.79 (+1.7%), edit 56.60 -> 58.23 (+2.9%).
### Verify attention as one batch (opt-in only)
- Forcing the prefill attention path for verify was neutral because the Coder output projection then fell back to one projection per row. With the grouped output projection also used after batched attention: JSON (88-token prompt) 47.39 -> 51.93 tok/s, generation 43.56 -> 45.28, but edit 62.71 -> 61.06 and review (2.9K prompt) 35.92 -> 33.47; at 30K context verify per cycle 95 -> 128 ms (generation 53.0 -> 40.3). Batched verify attention only wins at very short contexts; kept as `DS4_V41_VERIFY_BATCH_ATTN=1`, off by default. Outputs differ from the per-row path (prefill attention kernels) but stay equivalent in quality.
- Per-row attention duplication cost: flash vec about 6 ms per cycle at short context; verify grows from about 77 ms (short) to 95 ms per cycle at 30K.
### Long-context verify: MQA decode attention kernel (kept)
- At 30K context verify is about 92-95 ms per cycle (77 at short context). Duplicating `flash_attn_ext_vec` there adds 10-14 ms per cycle; the candidate indexer about 0. The batched prefill path is slower at 30K (`glm_indexer_scores_batch` about 4.8 ms per call, mixed attention 78 us per row).
- `kernel_ds4_mqa_decode_f16_512`: the vec kernel's split-K partials (32 splits, same reduce kernel and layout, sink in split 0), but one threadgroup applies each staged f16 KV row (K == V) to 8 heads instead of every head re-reading it. Used outside `--quality` without a mask; `DS4_METAL_DISABLE_MQA_DECODE=1` restores pad + vec.
- Kernel at 30K 45.9 -> 25.5 us. Plain decode prompt2 40.28 -> 41.80 (+3.8%, 4 pairs); 30K plain 40.4/40.0 -> 41.4/42.2; DSpark 30K verify 92.6 -> 90.8 ms per cycle; DSpark JSON 51.96 -> 53.37, edit 64.03 -> 66.63 (3 pairs). 30K retrieval 5/5. `--quality` unchanged; other outputs not bit-identical to the vec kernel.
## 2025-11-28 Prefill
Timeline of a 2939-token prefill (6.9 s GPU): indexed mixed attention 16%, Q5_K matmuls 21% (classic `mul_mm_q5_K_f32` 11%), F32 matvec `mul_mv_f32_f32_4` 9%, routed experts on the matrix units 24%, bf16 rounding passes 7%, copies 4%, HC weighted sums 4%.
- Kept: Q5_K/Q4 matmuls whose row count is not a multiple of 32 (a prompt's last chunk, compressed rows) fell back whole to the classic kernel. The 128-aligned (or 32-aligned) prefix now takes the tensor path and only the remainder the others (`DS4_METAL_DISABLE_NAX_SPLIT=1`). 2.9K prefill 345.9 -> 366.4 tok/s (5 pairs).
- Kept: F32 prefill matmuls (HC mixing, compressor, indexer) ran the per-row matvec at about 256 GFLOP/s. From plan_tok >= 256 outside `--quality` they take the router's tiled `kernel_mul_mm_f32_f32_full` (float simdgroup matrices; a row's sums still do not depend on the dispatch size) (`DS4_METAL_DISABLE_F32_PREFILL_MM=1`). 2.9K prefill 405.5 -> 431.3 (4 pairs); 30K 716.5 -> 749.4, retrieval 5/5. Greedy output diverges early on prompt2 (a near tie between two real bugs in the reviewed code); `--quality` unchanged.
- Kept (on by default since the owner chose it; `DS4_METAL_DISABLE_F16_PROJ_TILED=1` restores the exact per-row kernel): prefill blocks of 256+ rows of the F16 compressor/indexer projections (`ds4_gpu_dsv41_projection_rows`, exact per-row by default) to the tiled F16 kernels, which compute in half precision. 2.9K prefill 431.0 -> 445.8 (+3.4%, 5 pairs), 30K unchanged (803 both), retrieval 5/5. The half-precision projections feed the compressed-row selection; check long-context retrieval when changing them.
- Not changed: indexed mixed attention (about 14%, float math at about 3.4 TFMA/s); routed experts on the matrix units (gate/up about 48 TFLOPS); `copy_u32` timeline cost (the copies are under 2 MB; likely pass waits).
- All three prefill changes together, direct alternating A/B (5 pairs, 2939-token prompt): 400.5 -> 473.0 tok/s (+18.1%), decode unchanged (42.23 / 42.39). 128K (131,770 tokens): F16 tiled on 855 vs off 812 tok/s, retrieval 5/5 both.

## 2026-12-24 DeepSeek-V4.1-Flash-1214 GSQ-RCO port
- New checkpoint: `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` rev `02631ea947c2548e52b520d72a8fe63d43804bf5`. Full 384-expert model (not pruned like the 1017 Coder): 5 IQ2_XXS shards (shard 1 is metadata-only, 0 tensors; shards 2-5 hold blk.0-39), Engram as a separate top-level file (`DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf`, 110.6 GB), and a separate DSpark drafter (`dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf`, 8.5 GB). IQ1_M / IQ1_S variants also exist.
- Shard-1 metadata checked against every engine expectation in `config_validate_deepseek41_model`: all ints/floats match the 1017 layout; `deepseek41.n_routed_experts` = 384, split.count = 5, Engram rows [384006168, 384016682] identical to the 1017 Coder.
- Engine: `ds41_coder_expert_count()` reads the expert count from the Coder metadata (192 or 384); the shape name is no longer hard-coded to 192; `DS4_MAX_EXPERT` 256 -> 512 so 384 fits. KV-cache model id: 7 = 192-expert (1017), new id 8 = 384-expert (uint8 field, safe; old caches with id 7 simply won't match). Server model id is dynamic (`deepseek-v4.1-flash-<1017|1214>-gsq-rco-coder` via `ds4_engine_gsq_rco_coder_variant()`); the 1017 id stays an alias. `ds41_coder_index_q_b()` accepts F16/F32 for the Coder graph indexer.
- DSpark: the 1214 drafter reads its own `dspark.n_routed_experts` (128) from its metadata; its target-layer check {37,38,39} matches the 1214 config. No engine change needed. Vision sidecar pairing was already revision-matched in the engine (generic for V4.1).
- Tools: `gguf-tools/deepseek41_coder_manifest.py` auto-detects the N-shard layout from shard names, `--quant/--reference-revision/--name` flags, per-variant repo/revision table; the 1017 symlink shard 6 is skipped from pieces. `gguf-tools/deepseek41_inspect_coder.py` generalized (header-only, no numpy). Fixture `tests/coder_expert_fixture.py` bumped to `DS4CEXP3` with the expert count in the header; slots {0,1,2,N/2-1,N/2,N-1} derived from the inventory's router width.
- Reference revisions: 1017 = `1bae0e1088993b9b82de08f59de5be5a34e42170`; 1214 = `8108c1f477ea07125394e8be834696f6f9b13cfe` (recorded in the nazeshinjite 1214 ds4 Q2/Vision GGUF headers; base repo HEAD is `1589ebaa...` but that is NOT what the sidecars record). The manifest tool only reads the first 64 MB of the reference GGUF.
