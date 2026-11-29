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
