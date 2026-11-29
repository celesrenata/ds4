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
