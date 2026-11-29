# Project Century benchmarks
Hardware: Apple M5 Max, 128 GiB, AC power, macOS 27.2.1. Base commit c144900. Entries are dated and name their commit.
Oracle and offline-replay numbers are model estimates, never production throughput.

## Full-context token index (ds4_tokidx), commit 0ef2196
`tests/test_tokidx` (fuzz against a brute-force oracle, rewind equivalence, two mutations caught). `tests/test_tokidx bench`, synthetic code-like stream with copied spans, max_probe 64, random lookup points in the second half of the context. Raw: `docs/data/century/tokidx_bench_2025-11-28.txt`.
| Tokens | Index MiB | Build ms | Lookup avg us | Lookup p99 us |
|---|---|---|---|---|
| 8,192 | 0.13 | 0.02 | 0.12 | 1 |
| 32,768 | 0.50 | 0.10 | 0.18 | 1 |
| 131,072 | 2.00 | 0.55 | 0.44 | 4 |
| 262,144 | 4.00 | 0.72 | 0.40 | 4 |
| 524,288 | 8.00 | 4.21 | 0.63 | 5 |
| 1,048,576 | 16.00 | 7.52 | 1.38 | 11 |
The legacy scan covers the last 131,072 tokens only. The index covers the whole session at 16 MiB for 1M tokens. Index memory is 8 bytes per token plus a hash table.
Candidate quality on captured greedy output (`tests/pld_replay.c`, raw `docs/data/century/pld_replay_edit_2025-11-28.txt`): on the 1,307-token edit prompt the index and the legacy scan draft nearly identically (98-100% acceptance); the prompt is short, so the index's gain is long-context only.

## Offline model: what the verifier must cost
Replay of the captured edit prompt (400 greedy tokens), prompt-lookup drafting only, min run 24, plain step 25.2 ms. Estimated tok/s = tokens / (25.2 ms per cycle + row_ms x drafted tokens).
| Extra verify row ms | cap 7 | cap 15 | cap 31 |
|---|---|---|---|
| 19.5 (measured, 5-8 row verify) | 47 | 48 | 48 |
| 12 | 65 | 68 | 70 |
| 8 | 81 | 88 | 92 |
| 5 | 100 | 112 | 120 |
| 3 | 118 | 138 | 150 |
Finding: with today's incremental verify cost, longer drafts do not help (accept stays 98-100%, the verify time grows with them). Reaching 100 tok/s on code edits needs the cost of an additional verified row to fall to about 5-7 ms at widths 15-31. Row cost, not draft length or acceptance, is the controlling variable. The measured 70 tok/s production edit rate implies the 8-row grouped verify is already well below 19.5 ms per row; the width sweep (next) measures the real curve.
Caveat: 400 tokens, one prompt; JSON and generation prompts produce no usable prompt-lookup drafts (min run 24), so this model applies to copy-heavy edits only.

## Adaptive draft-length controller (ds4_specctl), offline replay
`tests/pld_replay.c` over four captured greedy runs (edit 1,307-token prompt, JSON, generation, review), plain step 25.2 ms, drafts from ds4_tokidx. Raw: `docs/data/century/pld_ctl_replay_2025-11-28.txt`. Estimates from a linear cost model, not measurements. Speedup is against plain decode.
The controller (`DS4_DSPARK_PLD_CTL=1`, opt-in) learns per run-length bucket and draft position the chance a token is accepted, then drafts the length that maximizes expected tokens per ms, or none.
| Extra row ms | Edit: best fixed cap (legacy 7 / index 31) | Edit: controller | JSON: fixed cap 31 | JSON: controller |
|---|---|---|---|---|
| 19.5 | 1.20x / 1.22x | 1.19x | 0.94x | 1.00x |
| 12 | 1.63x / 1.76x | 1.65x | 0.97x | 1.00x |
| 8 | 2.01x / 2.31x | 2.38x | 0.98x | 1.20x |
| 5 | 2.43x / 3.02x | 3.39x | 0.99x | 1.33x |
Generation and review prompts: no usable drafts either way (1.00x).
Reading: the controller costs up to 3% against the best fixed cap while rows are expensive (it must learn), never loses to plain decode, and gains as rows get cheaper. It also finds JSON key-repeat drafts worth taking once rows cost 8 ms or less. Row costs `DS4_DSPARK_CTL_PLAIN_MS` / `DS4_DSPARK_CTL_ROW_MS` default to 25.2 / 12 and must be calibrated from the measured width curve before it becomes the default. Unit tests: `make test-specctl`.

## First GPU session (2025-11-28, AC power, engine = Century commits on c144900, production server stopped)
Checks: `kernel_ds4_argmax_rows` equals the host argmax on all cases (`make test-gpu-argmax-rows`). Edit-prompt output is byte-identical with the index vs the legacy scan and with `DS4_VERIFY_GPU_ARGMAX=1` vs off. The argmax speed effect is inside run noise on this prompt (75.2 / 72.8 / 75.6 tok/s, single runs); not yet shown.

### Verification width curve, ORACLE drafts (verifier ceiling, not production throughput)
Edit prompt, 320 tokens, drafts taken from captured greedy output, every draft accepted (mean accepted = W-1 at every width, so the wide verifier reproduces the greedy tokens). One run per width. Raw: `docs/data/century/width_sweep_oracle_edit_2025-11-28.jsonl`.
| Rows W | Decode tok/s | Verify ms per cycle | Peak RSS MB |
|---|---|---|---|
| 1 (plain) | 45.1 | | 520 |
| 2 | 48.5 | 41 | 518 |
| 4 | 57.3 | 70 | 522 |
| 6 | 61.2 | 98 | 524 |
| 8 | 74.0 | 108 | 527 |
| 9 | 44.7 | 202 | 529 |
| 12 | 55.5 | 218 | 534 |
| 16 | 60.2 | 266 | 538 |
| 20 | 66.1 | 302 | 548 |
| 24 | 69.2 | 348 | 550 |
| 32 | 98.7 | 324 | 562 |
| 48 | 91.3 | 527 | 587 |
| 64 | 119.6 | 535 | 607 |
Findings: (1) marginal row cost is about 5 ms between 6 and 8 rows, then a cliff at 9 rows (+94 ms), where the 2-8 row kernels (expert dedup, small-batch Q5_K) stop applying; (2) beyond the cliff the cost is about 11-12 ms per row until 24 rows, then a second regime from 32 rows (324 ms for 32, 535 ms for 64, about 8 ms per row marginal) where the prefill-class kernels take over; (3) memory grows about 1.4 MB per verify row. Widths 9-24 are slower than 8 rows. The oracle number at 64 rows (119.6) is a ceiling.

### Real drafts: prompt-lookup cap 7 vs 63 (the 8-row limit lifted)
Edit prompt, 380 tokens, index drafts, 4 alternating pairs, output byte-identical in every pair. Raw: `docs/data/century/pld_cap_ab_edit_2025-11-28.txt`.
| Cap | Decode tok/s (4 runs) | Mean |
|---|---|---|
| 7 (current) | 64.9, 65.0, 64.3, 65.0 | 64.8 |
| 63 (64-row verify) | 95.0, 95.9, 98.9, 98.4 | 96.9 (+49%) |
Single runs at caps 15 / 31: 59.9 / 81.5. The linear-cost controller (`DS4_DSPARK_PLD_CTL=1`) lost at every cap (71-72 tok/s at cap 63) because the real cost curve is not linear: it needs the measured cost table.
Scope: one 1.3K-token edit prompt where the output copies the source. This does not yet show a general coding gain.

### Wide verify with real drafts across prompts, 3 alternating runs each, 256 tokens, greedy, DSpark, AC power
Build: `-DDS4_VERIFY_WIDTH=64`. `cap 7` = today's prompt-lookup cap; `cap 63` = full width; `cap 63 + ctl` = `DS4_DSPARK_PLD_CTL=1` with the measured cost table (`ds4_specctl_use_m5max_costs`). Raw: `docs/data/century/pld_config_ab_2025-11-28.txt` (runs of the same config differ by up to 3 tok/s between sessions; compare within a block).
| Prompt | cap 7 | cap 63 | cap 63 + controller |
|---|---|---|---|
| Code edit | 68.9 | 98.7 (+43%) | 93.4 (+36%) |
| Code review (2.9K prompt) | 43.8 | 41.6 (-5%) | 43.8 (0%) |
| JSON tool calls (earlier block) | 57.7 | 57.4 | 57.5 |
| Code generation (earlier block) | 47.4 | 47.6 | 47.5 |
Reading: widening the cap helps only copy-heavy edits; on review, long drafts that get rejected waste a wide verify, and the controller removes that loss at the price of about 5 tok/s on edits. JSON and generation get no drafts either way.
Output identity: the edit, JSON and generation outputs are byte-identical across cap 7 / 63 / controller. The review output differs between configs. Divergence points (characters into the output): plain vs cap 7 at 215, cap 7 vs cap 63 at 668; each is an equivalent rewording at a near tie ("undefined" vs "never maintained"). That is the same class as the journey's documented prompt2 near tie, not a new failure. A teacher-forced logit comparison of the wide verifier against single-token decode is still owed.
Not shown: whether the wide verifier gives the same top-1 as narrow verification across every position and context (the oracle sweep accepted every draft through 64 rows on one prompt).

### Implementation notes from the session
- Four callers (CLI x2, server, agent) capped a cycle at 17 committed tokens with `int toks[17]`; they now size from the verify width (`DS4_SPEC_ACCEPT_MAX`).
- Controller priors for long matching runs were raised (run bucket 64: 0.998, 32-63: 0.96) after the first measurement showed it under-drafted copied spans (85 vs 103 tok/s).
- A zsh pitfall cost one invalid block of runs (an empty `DS4_DSPARK_PLD_CTL=` counted as on); the config blocks above were rerun with explicit variables.

## The 9-row cliff: cause and fix (2025-11-28)
### Cause (encoder timeline, `DS4_METAL_ENCODER_TIMELINE=FILE`, oracle drafts)
GPU kernel time per verify cycle: 115 ms at 8 rows, 224 ms at 9. Raw: `docs/data/century/timeline_verify_8_vs_9_rows_2025-11-28.txt`.
The per-kernel split is reproducible with `speed-bench/tl_agg.py` (groups long verify batches and reports per-kernel ms) and `speed-bench/tl_agg2.py` (profile after the last prefill batch). They read raw timeline files such as `tl_8.txt`, `tl_9.txt`, `tl_16.txt`; those ~26 MB timelines are not committed, so regenerate them with `DS4_METAL_ENCODER_TIMELINE=FILE` first.
- Dense Q5_K: the 2-8 row cooperative kernels (about 21 ms) gave way to the classic `kernel_mul_mm_q5_K_f32` (96 ms).
- Routed experts: the grouped kernels (`kernel_ds4_grp_*`, about 46 ms) gave way to per-token `kernel_mul_mv_id_*` (67 ms).
### Fix 1: `kernel_ds4_q5_K_coop_wide` (metal/dense.metal)
The cooperative Q5_K kernel with up to four 8-row token tiles per dispatch; each lane decodes its weight runs once per K step and applies them to every tile; grid z covers further 32-row chunks. Used for 9..64 rows inside a verify step, except at whole multiples of 32 rows on outputs >= 16384 where the existing TensorOps tiles are faster. `DS4_Q5_COOP_WIDE_MAX=8` disables.
Kernel check (`speed-bench/q5_mt_check.c`, synthetic weights, against the one-token kernel): relative RMS 2.3-3.3e-4 at every width, the same class as the 2-8 row cooperative kernel (2.4e-4). Speed vs the previous path:
| Shape (in x out) | 9 rows | 16 rows | 32 rows | 64 rows |
|---|---|---|---|---|
| 4096 x 1024 | 0.034 vs 0.110 ms | 0.032 vs 0.110 | 0.047 vs 0.093 | 0.052 vs 0.113 |
| 5120 x 2304 | 0.045 vs 0.198 | 0.046 vs 0.195 | 0.073 vs 0.137 | 0.133 vs 0.176 |
| 4096 x 129280 (head) | 1.44 vs 2.69 | 1.47 vs 2.70 | 2.20 vs 1.55 (old kept) | 4.48 vs 2.33 (old kept) |
### Fix 2: grouped experts above 8 tokens (metal/moe.metal)
`kernel_ds4_grp_pair_swiglu` / `kernel_ds4_grp_down` take grid y = chunk of 8 of an expert's tokens, so the per-token register accumulators stay at 8. Measured crossover against the TensorOps prefill experts (verify ms, oracle): grouped wins at 16/20/24/28 rows (186/234/273/314 vs 202/260/304/341), prefill experts win from 32 rows (307/370/419/484 vs 336/432/512/653 at 32/40/48/64). Default limit 31 tokens (`DS4_METAL_GRP_MAX_TOKENS`).
Tests: `make test-metal-coder-experts` now runs twice (normal and `DS4_TEST_VERIFY_SCOPE=1`) and checks a 24-token batch of real experts against the float64 reference (`wide24_err` 1.1-1.9e-6). Mutation (ignore the token-chunk offset) fails all four 24-token cases (errors 5-12.5).
### Scope
Both fixes run only inside a speculative verify step (`ds4_gpu_set_verify_scope`, set around the verify batch). Without the scope, a prompt's 9-64 row prefill tail also took them and changed greedy outputs of JSON and generation prompts in plain decode (raw: `wide_kernels_ab_prefill_unscoped_2025-11-28.txt`); with it, those outputs match the first session's hashes again.
### Oracle width curve after both fixes (one run per width; verifier ceiling)
Raw: `docs/data/century/width_sweep_oracle_edit_wide_kernels_2025-11-28.jsonl`.
| Rows | Before tok/s | After tok/s | Verify ms before / after |
|---|---|---|---|
| 8 | 74.0 | 76.3 | 108 / 105 |
| 9 | 44.7 | 75.1 | 202 / 120 |
| 12 | 55.5 | 82.0 | 218 / 146 |
| 16 | 60.2 | 87.9 | 266 / 182 |
| 24 | 69.2 | 89.1 | 348 / 268 |
| 32 | 98.7 | 105.3 | 324 / 304 |
| 48 | 91.3 | 115.8 | 527 / 413 |
| 64 | 119.6 | 135.6 | 535 / 472 |
### Real drafts (prompt lookup, ds4_tokidx), 3 alternating runs per config, scoped build
Desktop load during this block (WindowServer about 46% CPU): every config about 7-12% slower than the earlier block; compare within the block. Raw: `wide_kernels_ab_scoped_2025-11-28.txt`.
| Prompt | cap 7 | cap 63 | cap 63 + controller | Output |
|---|---|---|---|---|
| Code edit | 67.7 | **97.1 (+43%)** | 89.4 | identical across configs |
| Code review | 41.4 | 38.6 (-7%) | 40.6 (-2%) | differs (near-tie rewording) |
| JSON | 52.1 | 51.9 | 52.2 | identical |
| Generation | 42.4 | 41.9 | 42.4 | identical |
The earlier, quieter block (prefill-unscoped build, same decode kernels) measured code edit 71.5 / **106.1** / 99.0.

## Full DSpark rerun (`speed-bench/century_draft_bench.sh`): stopped, contaminated
Started to rerun every DSpark row of the README table (deployed 291819a vs e55f7af width 64, alternated). Stopped after 9 runs: unrelated jobs had started on the machine (an 8-process `key_study.py` NVFP4 study at 2-3 GB and 35-83% CPU per worker, an `inkling2-quality selftest`, git, and macOS `deleted_helper`). Short-prompt prefill fell to 32 tok/s (normally 119) and the deployed build's edit decode to 60 (normally 70). Kept for the record only: `docs/data/century/draft_bench_CONTAMINATED_2025-11-28.jsonl`. Do not cite.

## Full DSpark rerun, 2025-11-29 (valid)
`speed-bench/century_draft_bench.sh`, deployed 291819a vs e55f7af width 64 (cap 63, controller off), alternated, production proxy and server stopped for the run, AC power. One `inkling2-quality selftest` (about one core) ran throughout; the deployed build measured about 10% below its README figures, so only same-session pairs are compared. The deployed 1M run was skipped as redundant (README: 46.5 tok/s, 5/5). Raw: `docs/data/century/draft_bench_2025-11-29.jsonl`.
| Prompt | Deployed decode (runs) | Century decode (runs) | Prefill deployed / Century | Retrieval | Output |
|---|---|---|---|---|---|
| Code edit | 62.1 (65.3, 57.9, 62.1) | 95.1 (98.5, 87.1, 95.1) | 438 / 443 | | identical |
| JSON | 53.7 (55.8, 50.2, 53.7) | 51.3 (50.5, 51.3, 53.8) | 135 / 133 | | identical |
| Generation | 41.2 (38.6, 41.2, 44.7) | 39.1 (38.4, 41.7, 39.1) | 124 / 125 | | identical |
| Code review | 39.0 (45.4, 36.3, 39.0) | 35.9 (39.2, 34.4, 35.9) | 430 / 424 | | differs |
| 30K | 45.1 (45.2, 45.1) | 45.3 (45.6, 45.0) | 671 / 678 | 5/5, 5/5 | identical |
| 128K | 50.7 | 48.2 | 735 / 736 | 5/5 | identical |
| 1M | (not rerun) | 44.0 | / 586 | 5/5 | |
Peak RSS (excluding mapped weights): Century +80-85 MB on short prompts (618 vs 536 MB on edit), equal at 30K/128K, 5.7 GB at 1M.
