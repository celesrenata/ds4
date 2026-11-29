# GSQ-RCO Coder benchmarks
## Current: engine 291819a (deployed) vs 392b0be (previously deployed)
Raw data: `docs/data/gsq_rco_bench_final_2025-11-28.json`.

- Machine: Apple M5 Max, 128 GiB, on AC power.
- Model: ISTA-DASLab GSQ-RCO Coder (HF revision `54229d38`) through the ds4 composite manifest.
- Drafter: `DeepSeek-V4.1-Flash-1017-DSpark-MXFP4.gguf` (`--dspark` rows).
- Builds: the two Nix store builds, run from their own `share/ds4`.
- Method:
  - One fresh process per run, builds alternated, greedy, `--nothink`.
  - Short prompts: 256 generated tokens at `-c 8192`, median of 3 runs.
  - 30K: 128 tokens at `-c 45056`, median of 2 runs.
  - 128K: 120 tokens at `-c 164096`, 1 run.
- Retrieval: needles found out of 5 (`tests/gsq_rco_context_probe.py`).

| Workload | Prompt tokens | Mode | Prefill before | Prefill now | Decode before | Decode now | Decode change |
|---|---|---|---|---|---|---|---|
| Code review | 2,939 | plain | 406 | **470** | 32.8 | **42.6** | +30% |
| Code review | 2,939 | DSpark | 401 | **487** | 27.1 | **44.6** | +65% |
| Code edit | 1,307 | plain | 355 | **465** | 32.8 | **42.9** | +31% |
| Code edit | 1,307 | DSpark | 358 | **488** | 33.2 | **70.0** | +111% |
| JSON tool calls | 88 | plain | 136 | 128 | 33.8 | **44.2** | +31% |
| JSON tool calls | 88 | DSpark | 147 | 140 | 32.6 | **56.8** | +74% |
| Code generation | 69 | plain | 113 | 119 | 34.1 | **44.0** | +29% |
| Code generation | 69 | DSpark | 124 | 131 | 31.2 | **47.0** | +50% |
| Retrieval, 30K (5/5 both) | 29,553 | plain | 689 | **798** | 32.4 | **42.5** | +31% |
| Retrieval, 30K (5/5 both) | 29,553 | DSpark | 676 | **773** | 32.6 | **49.6** | +52% |
| Retrieval, 128K (5/5 both) | 131,770 | plain | 729 | **839** | 32.0 | **41.5** | +29% |
| Retrieval, 128K (5/5) | 131,770 | DSpark | not measured | **862** | not measured | **55.2** | |
| Retrieval, 1M (5/5 both) | 1,030,254 | plain | 595 | **655** | 28.9 | **38.1** | +32% |
| Retrieval, 1M (5/5) | 1,030,254 | DSpark | not measured | **650** | not measured | **46.5** | |

All rates are tokens per second.

Notes:
- **Plain decode** is about 42-44 tok/s up to 128K and 38.1 at 1M, up from about 32-34 (28.9 at 1M).
- **DSpark** now beats plain decode on every workload here, including code review, where it used to lose (27.1 vs 32.8 before).
  - Code edits gain most (70 tok/s): copied spans are drafted by prompt lookup, up to 7 tokens per verify.
- **Prefill on 69-88 token prompts** is per-request overhead, not throughput. The small before/after differences there are noise.
- **Production** (`com.celes.deepseek-v41-1017-server`, port 8085) runs DSpark at `--ctx 1048576`, one resident session (92.12 GiB planned). The server log shows 72.7-73.7 tok/s decode on code edit and 58.6 on JSON.
- **1M:** one run each, 5/5 retrieval on both builds, 84.64 GiB planned in plain decode and 92.12 GiB with DSpark. Plain decode at 1M is slower than at short context (38.1 vs about 42-44 tok/s) because attention reads the larger KV state.
- `--quality` output is unchanged by the speed work.
  - Outside `--quality`, greedy output is not bit-identical to 392b0be. Several kernels changed their summation order (see `docs/GSQ_RCO_JOURNEY.md`).

What changed between the builds, in short:
- **Decode:**
  - IQ1_M expert dots read a half-precision grid.
  - The MQA attention kernel reads each KV row once for 8 heads.
- **DSpark verify:**
  - Small-batch and cooperative Q5_K kernels.
  - Grouped expert batches.
  - The grouped attention output projection runs in one dispatch.
  - Per-row HC input.
  - FFN overlap.
- **Drafting:**
  - Hybrid prompt-lookup drafting, with drafts up to 7 tokens.
- **Prefill:**
  - Unaligned row batches stay on the matrix units.
  - Tiled F32 and F16 projection kernels.

Each change has an environment switch that restores the old path; the journey document lists them.

## Earlier: engine ac4835f
Engine `ac4835f`, Coder revision `54229d38`, M5 Max 128 GiB, greedy, `--nothink`, one fresh process per run, two runs each. Raw data: `docs/data/gsq_rco_bench_2025-11-28.json`.

| Model | Prompt | Prefill tok/s | Decode tok/s | Planned memory |
|---|---|---|---|---|
| Coder, resident | 2939 tok (C code review) | 323, 334 | 31.7, 32.6 | 71.4 GiB |
| Coder, resident | 19 tok | 48, 48 | 32.8, 32.7 | 69.6 GiB (ctx 4096) |
| Production Q2 + SSD streaming 70 GB | 2939 tok | 168, 158 | 16.4, 16.1 | 82.7 GiB |

Caveats for this older table:
- The Q2 numbers come from a cold expert cache in each process. The long-running server keeps a warm cache, so its steady-state decode may be higher.
- 1 to 2 runs are not enough for variance estimates.
- Rejected or superseded: the per-row grouped attention output (the first working version) gave 137 tok/s prefill. Its stage profile showed 10.6 s of 18.5 s in attention output. It was replaced by the batched group-permute path.
