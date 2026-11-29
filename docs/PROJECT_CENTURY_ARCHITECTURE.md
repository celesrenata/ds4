# Project Century architecture notes
Source audit at base c144900 plus Century commits. Items marked (predicted) are from reading code and are confirmed or refuted by the GPU width sweep (`speed-bench/century_width_sweep.sh`).

## 1. Verification width: dependency audit
Build knob: `-DDS4_VERIFY_WIDTH=N` sets `DS41_VERIFY_ROWS` (ds4_deepseek41_dspark.h) and `DS4_TP_BATCH_MAX_ROWS` (ds4_tp.h). Neural drafts stay at `DS41_DRAFT_ROWS` = 5; prompt-lookup and oracle drafts use the full width (`DS4_DSPARK_PLD_MAX`).

### Scales with the macro (no change needed)
| State | Where | Size at W rows |
|---|---|---|
| Raw sliding-window slots overwritten by verify, saved for rollback | `d->old_raw`, 40 layers x W x 2 KiB | 80 KiB x W (5 MiB at 64) |
| Draft-feature snapshots | `d->old_features`, 3 stages x W x 16 KiB | 48 KiB x W |
| Compressor pool carries (4 owners x kv+score) per row | `d->verify_pool` | 16 KiB x (W+1) |
| Per-row graph copies | `d->verified[W+1]`, `graphs[W]` | one struct per row |
| Per-row logits (device and host) | `verify_logits`, `host_verified` | 517 KB x (W+1) each: 33 MB each at W=64 |
| Engram history | `ds4_engram_history` = 3-token tail | negligible |
| Engram second-table rows | `engram_rows_b`, DS41_SCRATCH | W x cols x dim floats |
Rollback is O(rows): each row's overwritten raw-ring slot, feature slot, positions and pool carry are saved before the verify and restored for rejected rows in `ds41_dspark_commit`. Compressed KV and indexer cache rows appended past the frontier are invisible until the position advances, so no context-sized copy happens. The raw ring has `DS41_DRAFT_WINDOW` = 128 slots; verify rows i and i' collide in the ring only if they are 128 apart, so widths below 128 are safe by construction (the sweep stops at 64).

### Hard limits that block or slow widths above 8 (predicted)
1. `ds4_gpu_encode_mul_mv_id_pair_swiglu_dedup` (ds4_metal.m): `rows > 8u` returns 0; the caller gates `n_tokens <= 8`, so 9+ rows lose the deduplicated expert gate/up path and use the older pair kernel (expert weights read per token, not per distinct expert) or the prefill grouped path. This is the main expected cost cliff: the dedup path is what makes verify experts cost "distinct experts" instead of "tokens x 6".
2. `ds4_gpu_dsv41_matmul_expand_rows` (`rows > 8u`): the fused HC expand matmul used by verify output rows. Falls back or fails above 8.
3. Q5_K dense verify kernels (`kernel_ds4_q5_K_mt_f32_r2..r8`, cooperative `q5_K_coop_mt`): selected for `n_tok` 2-8 (about ten `n_tok <= 8u` gates in ds4_metal.m). Above 8 rows the code takes the prefill-class Q5_K matmul, which stages tiles through threadgroup memory and is slower at 9-16 rows. Candidate for r16/r32 variants of the register-dequant kernel (the cooperative layout probe shows lanes hold runs of 4 K values for fixed rows, so the dequantized weight can be applied to more rows with a larger right-hand tile).
4. Attention in verify runs per row with the decode kernels, so it scales linearly with width. The journey measured the flash vec kernel at about 6 ms per cycle at short context and verify growing from about 77 ms to 95 ms per cycle at 30K context (8-row blocks). Not a limit, a cost; the shared-KV multi-position kernel targets it.
5. `DS4_DSPARK_MAX_BLOCK_SIZE` = 16 bounds the drafter block and TP worker verify block checks (`ds4_session_tp_spec_cycle`). Single-host V4.1 verify does not use it; two-host TP would need it raised with the width.
6. Per-row full-vocabulary logits: every verify row computes the 129,280-row Q5_K head and the host reads back count x 517 KB (33 MB at 64 rows) to argmax on the CPU. A greedy GPU argmax per row would remove the readback and the CPU scan (to be measured; likely 2-5 ms per wide cycle).
7. Server: `ds41_session_speculate` clamps `cap` to `DS41_VERIFY_ROWS`; streaming and cancellation are checked once per cycle, so wider blocks lengthen the longest uninterrupted GPU burst (at 32 rows about 300 ms if rows stay near today's cost).

### Not yet audited
Disk-cache save/restore during a pending verify block, session rewind interaction with the token index (the index syncs by tail window and falls back to a full prefix compare, so a rewind is handled, but there is no end-to-end test yet), and exact-sampling mode (`--mtp-exact-sampling`) at widths above 8 (neural drafts only; prompt lookup is skipped in exact mode).

## 2. Drafting stack (CPU, model-free)
- `ds4_tokidx`: per-session 4-gram hash chain over every committed token, 8 bytes/token plus a hash table (16 MiB at 1M tokens). Exact undo on rewind. Candidates ranked by matching-run length (cap 64), newest on ties. Session-scoped: it copies the tokens of its own session and is freed with it, so no cross-session reads.
- `ds4_specctl`: count-based expected-value controller (see the benchmarks page). Opt-in until its cost constants are calibrated.
- Both feed the existing verifier: every drafted token is verified by the target, so a bad candidate costs time only.

## 3. Mutation and regression tests present
`tests/test_tokidx.c`: fuzz against a brute-force oracle plus rewind equivalence; two mutations (skip the chain undo; admit the suffix itself as a candidate) are caught. `tests/test_specctl.c`: seven behaviors. GPU-side width tests (reject at every position, ring wrap, compression boundary, rewind) are planned and need the model.
