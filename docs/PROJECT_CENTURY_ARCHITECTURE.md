# Project Century architecture

[Overview](PROJECT_CENTURY.md)

How wide speculative verification works in the engine, what depends on the verification width, and which kernel runs when.

## One speculative cycle

1. **Guess.** `ds41_session_speculate` (ds4.c) gets up to N-1 guessed tokens:
   - prompt lookup through the session index (`ds41_pld_propose`, `ds4_tokidx`), up to `DS4_DSPARK_PLD_MAX`;
   - otherwise the neural DSpark drafter, up to 5 tokens (`DS41_DRAFT_ROWS`, unchanged);
   - for measurement only, the oracle (`DS4_CENTURY_ORACLE`).
2. **Check.** `ds41_dspark_verify` (ds4_deepseek41_dspark.h) runs the current token plus all guesses through the model in one batch at consecutive positions. Before it does, it saves the state each row will overwrite (see "Rollback").
3. **Accept.** The host compares each row's top token with the next guess and keeps the matching prefix. With `DS4_VERIFY_GPU_ARGMAX=1` the GPU picks the top tokens and only those are copied back.
4. **Commit.** `ds41_dspark_commit` restores the saved state of every rejected row, then sets the session to the last accepted row.

N is the verification width: `DS41_VERIFY_ROWS` = `DS4_TP_BATCH_MAX_ROWS` = `DS4_VERIFY_WIDTH`, fixed at compile time (default 8).

## Rollback

A rejected row must leave no trace. Each verify row changes:

| State | Saved before the check | Size per row |
|---|---|---|
| Raw attention window slot (128-slot ring, 40 layers) | `old_raw` | 80 KiB |
| Drafter feature slot and its position (3 stages) | `old_features`, `old_positions` | 48 KiB |
| Compressor pooling carry (4 owners, values and scores) | per-row `verify_pool` | 16 KiB |
| Residual, hyper-connection weights, logits | per-row graph copy | about 0.6 MB |

Compressed KV rows and indexer rows written past the accepted position are not restored. They are never read, because every reader stops at the current position, and the next accepted token overwrites them. Rollback therefore costs a few hundred KB per rejected row and never copies anything proportional to the context.

Two rows of one check can only collide in the 128-slot raw ring if they are 128 positions apart, so any width below 128 is safe. Engram history is a 3-token tail carried per row.

This is from reading the code. There are no automated tests yet that reject at every position, or across compression boundaries, ring wraps and rewinds.

## Everything sized by the width

| Item | File | At width 64 |
|---|---|---|
| Saved raw slots, features, pool carries | ds4_deepseek41_dspark.h | about 9 MB |
| Per-row logits on the GPU and host | ds4_deepseek41_dspark.h | 33 MB each |
| Per-row graph copies | ds4_deepseek41_dspark.h | 65 structures |
| Second Engram table rows | ds4.c `DS41_SCRATCH` | `engram_rows_b` |
| Callers' accepted-token buffers | ds4_cli.c, ds4_server.c, ds4_agent.c (`DS4_SPEC_ACCEPT_MAX`) | 65 tokens (was a fixed 17) |
| Tensor-parallel batch staging | ds4_tp.c | scales with `DS4_TP_BATCH_MAX_ROWS`; two-Mac mode not tested |

Measured peak memory rises about 1.4 MB per verify row.

## Which kernel runs

Inside a verify step the engine sets `ds4_gpu_set_verify_scope(1)`. The new wide paths are used only inside that scope, so prompt processing and ordinary decoding run exactly the kernels they did before.

### Dense Q5_K projections (`ds4_gpu_matmul_quant_tensor`, ds4_metal.m)

| Tokens | Kernel |
|---|---|
| 1 | SIMD matrix-vector kernel |
| 2-8 | `kernel_ds4_q5_K_coop_mt` (weights decoded in registers onto the matrix units) |
| 9-64, verify only | `kernel_ds4_q5_K_coop_wide` (same, with up to four 8-token tiles per decoded weight) |
| 32 or 64, outputs of 16,384 or more | general TensorOps matrix kernel, which measured faster there |
| larger, or outside verify | general prefill matrix kernels |

### Routed experts (`ds4_gpu_routed_moe_batch_tensor`)

| Tokens | Kernel |
|---|---|
| 1 | two-dispatch fused decode kernels |
| 2-8 | grouped kernels `kernel_ds4_grp_pair_swiglu` / `kernel_ds4_grp_down`: each active expert's weights read once for all its tokens |
| 9-31, verify only | the same grouped kernels, an expert's tokens split into groups of 8 on grid dimension y |
| 32 and up | TensorOps prefill expert kernels |

The 31-token limit comes from the measured crossover (benchmarks section 3).

## What the width audit predicted, and what was true

Before the first GPU run, a code audit listed what should break above 8 rows. The encoder timeline then showed what actually did.

| Prediction | Outcome |
|---|---|
| The expert "dedup" kernel stops at 8 rows | True, but irrelevant: it serves MXFP4 experts only and the Coder never used it. The real expert cliff was the grouped kernels. |
| The 2-8 row Q5_K kernels stop at 8 rows | True: the largest single cost (21 -> 96 ms per check). |
| The hyper-connection expand matmul stops at 8 rows | Not measured on its own. All kernels other than Q5_K and experts together grew from about 48 to 61 ms per check. |
| Reading back every row's logits gets expensive | Fixed with the GPU winner pick; no measurable speed difference at the widths tested. |
| Fixed 17-token buffers in callers | Not predicted. Found on the first 24-row run (guesses capped at 16) and fixed. |

## Not yet built

- Shared reading of past attention keys and values across verify positions. Attention is about 7-13 ms per check at short context and grows with context.
- Sharing dense projections or experts across sessions.
- Width chosen at runtime. The width is a compile-time constant, and the 33 MB of per-row logits at width 64 is allocated even when unused.
