# GSQ-RCO Coder benchmarks

Raw data: `docs/data/gsq_rco_bench_2025-11-28.json`. Engine `ac4835f`, Coder revision `54229d38`, M5 Max 128 GiB, greedy, `--nothink`, one fresh process per run, two runs each.

| Model | Prompt | Prefill tok/s | Decode tok/s | Planned memory |
|---|---|---|---|---|
| Coder, resident | 2939 tok (C code review) | 323, 334 | 31.7, 32.6 | 71.4 GiB |
| Coder, resident | 19 tok | 48, 48 | 32.8, 32.7 | 69.6 GiB (ctx 4096) |
| Production Q2 + SSD streaming 70 GB | 2939 tok | 168, 158 | 16.4, 16.1 | 82.7 GiB |

Caveats: Q2 numbers come from a cold expert cache in each process; the long-running server has a warm cache, so its steady-state decode may be higher. 1 to 2 runs are not enough for variance estimates. No result above 3K context yet.

Rejected or superseded: the per-row grouped attention output (first working version) gave 137 tok/s prefill; stage profile showed 10.6 s of 18.5 s in attention output. Replaced by the batched group-permute path.
