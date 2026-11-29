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
