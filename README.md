<p align="center">
  <img src="logo.svg" alt="DwarfStar logo" width="220">
</p>

# Celes Renata fork of DwarfStar (ds4)

This is a **fork of Salvatore Sanfilippo's DwarfStar / `ds4`** project, maintained
by Celes Renata at `github.com/celesrenata/ds4`. It is not a new inference
engine: it is the same small, native, model-specific C/Metal engine, extended
with a Metal-first performance line and a set of upstream PR integrations.

The upstream project (`github.com/antirez/ds4`) remains the reference
implementation. This fork tracks it and adds its own commits on top. The
README below documents **what this fork actually ships**, what it changes
relative to upstream, and how its measured performance compares with the
upstream `ds4` baseline.

## What this fork is

The fork's working line is named `v41-1017-upstream` and its main branch is
`origin/main`. It focuses on **DeepSeek V4.1 Flash (1017 checkpoint)** on
**Apple Metal**, while keeping the upstream Flash / PRO / Qwen / GLM code
paths in the source.

Two structural facts matter:

1. **GLM is disabled by default.** The `Makefile` sets `DS4_ENABLE_GLM ?= 0`
   and the model dispatcher refuses `glm-dsa` / `glm5-next` GGUFs unless
   the build is re-enabled. This is a deliberate scope reduction, not a
   deletion: the GLM code is still present and can be compiled back with
   `make DS4_ENABLE_GLM=1`.
2. **DeepSeek V4.1 Flash is the primary target.** The fork adds V4.1
   Metal decode/prefill work, SSD expert streaming, hotlist seeding, live
   KV rewind, and decode-queue scheduling that upstream does not yet
   ship on this branch.

If you want upstream behavior, use `github.com/antirez/ds4`. If you want
this fork's Metal-focused V4.1 line, use this repository.

## Build

From the repository root:

```sh
make
```

On Apple Silicon this builds the Metal engine. Other targets are unchanged
from upstream:

| Target | Build |
| --- | --- |
| Metal on Apple Silicon | `make` |
| DGX Spark | `make cuda-spark` |
| Strix Halo / Framework Desktop | `make strix-halo` |
| One or more CUDA cards | `make cuda-generic` |

To compile the GLM paths back in:

```sh
make clean
make DS4_ENABLE_GLM=1
```

The fork's [`docs/GLM_DISABLED.md`](docs/GLM_DISABLED.md) explains exactly what
is switched off (model dispatch, GLM config validators, GLM-only test targets)
and how to restore it.

## Model focus

The fork's tested model line is **DeepSeek V4.1 Flash**, checkpoint 1017:

```sh
./download_model.sh ds41f-q2
./ds4 -m gguf/DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf \
  --ssd-streaming --ctx 32768
```

Q2 is the practical starting point on a 128 GB Mac; Q4 needs SSD streaming
or a 512 GB machine. The fork also keeps upstream Flash (0731), PRO, Qwen3.8
Flash Next, and GLM 5.3 Flash downloads available, but its own performance
work is concentrated on V4.1 Flash.

## What the fork changes vs upstream ds4

The fork's commits fall into these groups:

### 1. V4.1 Metal decode scheduling

- **Single-host SSD decode queue** (`DS4_METAL_ENABLE_V41_STREAM_DECODE_QUEUE`,
  now default-on for single-host non-quality SSD decode). This reuses the
  bounded Metal command queue across layers instead of waiting at every layer.
- **Decode timing breakdown** (`DS4_V41_STEP_TIMING`, `DS4_V41_LAYER_TIMING`)
  for attribution, diagnostic only.
- **Top-512 decode index scoring**, long-context decode work, and fused
  island decode paths.

### 2. SSD expert streaming

- **Routing hotlist seeding** (`DS4_METAL_STREAMING_EXPERT_HOTLIST`,
  `--ssd-streaming-preload-experts N`, `DS4_METAL_STREAMING_EXPERT_AUTO_PRELOAD_CAP=N`).
  V4.1 seeds its expert cache from a recorded `(layer, expert)` table at session
  create, clamped to the cache budget. The shipped table records 117,840
  selections and 9,448 pairs.
- **Packed expert file** for contiguous expert reads.
- **Prefetch the next layer's experts during idle disk time**.
- **Slab residency** was tried and reverted: on an M5 Max 128 GB it gave no
  win and equal memory.

### 3. KV cache and sessions

- **Continued KV checkpoints** aligned with the prefill chunk schedule
  (upstream #1340 and #1342), with barrier writes before the rename.
- **Layer-major prefill chunk boundaries** made saveable (upstream #1345).
- **Live KV rewind** for rewritten client histories, including GLM-5.3
  recurrent-state snapshots (`DS4_GLM_REWIND_SLOTS`, `DS4_GLM_REWIND_STRIDE`).
- **`--kv-cache-cold-anchor last-user`** cuts the cold checkpoint before the
  prompt's final user turn (upstream #1323).

### 4. Server and agent

- **Image history auto-reduction** (`DS4_VISION_KEEP_IMAGES=N`, 1..1024) and
  a raised limit of 256 images per request (upstream #1022 / #1245).
- **Vision client and compaction recovery** checks.
- **Agent hints** (`/hints on|off`) and reliable file tools/background jobs.
- **Agent cache string validation** under ASan.

### 5. Metal kernel work

- **TensorOps / M5 Neural Accelerator lift** for routed MoE.
- **Zero-copy payload spans** (direct write/read into shared Metal buffers).
- **Double-buffered Q staging** in the LLT kernel.
- **Per-stream queue overlap** for batched session decode.
- **Qwen decode/prefill specialization** (M6 tuning separate from DeepSeek
  and GLM kernel selection).

## Performance: fork vs upstream ds4 baseline

The upstream `ds4` recorded baseline is the DeepSeek V4 Flash Q2 sweep on
an M5 Max with 128 GB RAM, 2048-token continued-prefill intervals, and 128
greedy generation tokens per frontier:

| Machine | Context | Prefill | Generation |
| --- | ---: | ---: | ---: |
| M5 Max, 128 GB | 2048 | 790.18 t/s | 39.35 t/s |
| M5 Max, 128 GB | 16384 | 572.53 t/s | 36.14 t/s |
| M5 Max, 128 GB | 32768 | 557.04 t/s | 34.36 t/s |
| M5 Max, 128 GB | 65536 | 398.50 t/s | 27.64 t/s |
| DGX Spark, 128 GB | 2048 | 825.76 t/s | 18.05 t/s |
| DGX Spark, 128 GB | 16384 | 872.44 t/s | 15.10 t/s |
| DGX Spark, 128 GB | 32768 | 855.94 t/s | 14.43 t/s |
| DGX Spark, 128 GB | 65536 | 822.98 t/s | 13.84 t/s |

These are **upstream baselines**, not fork measurements. The fork's own
measured results, from the workflow reports in `.agents/tasks/`, are:

### V4.1 SSD decode queue (M2 Ultra, 192 GiB)

Historical base (2026-09-13), upstream `bd66c40`:

| Run | Variant | Prefill t/s | Decode t/s (512 tokens) | First token ms | Steady t/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | control | 68.30 | 10.28 | 382.664 | 10.34 |
| 2 | candidate | 66.55 | 11.36 | 362.478 | 11.43 |
| 3 | candidate | 68.63 | 11.41 | 370.835 | 11.49 |
| 4 | control | 68.96 | 10.28 | 404.379 | 10.35 |

Mean 512-token decode: **10.280 → 11.385 t/s (+10.7%)**. All four decoded
outputs are identical.

Revalidated base (2026-09-14), upstream `a04f46f`:

| Run | Variant | Prefill t/s | Decode t/s | First token ms | Steady t/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | control | 67.40 | 10.13 | 394.734 | 10.19 |
| 2 | candidate | 66.23 | 11.30 | 330.683 | 11.37 |
| 3 | candidate | 66.39 | 11.33 | 362.067 | 11.40 |
| 4 | control | 68.84 | 10.21 | 353.083 | 10.27 |

Mean 512-token decode: **10.170 → 11.315 t/s (+11.3%)**.

Flash-1017 revalidation (2026-10-30), base `ee7e840`, M2 Ultra, 192 GiB,
`iogpu.wired_limit_mb=0`:

| Run | Switch | Prefill t/s | Decode t/s | Steady decode t/s |
| --- | --- | ---: | ---: | ---: |
| 1 | 0 | 57.20 | 10.48 | 10.56 |
| 2 | 1 | 58.40 | 12.62 | 12.71 |
| 3 | 1 | 54.56 | 12.29 | 12.38 |
| 4 | 0 | 60.76 | 11.05 | 11.11 |

Mean decode: **10.765 → 12.455 t/s (+15.7%)**. All four decoded texts are
byte-identical.

Combined candidate + validation tree (`8da8039`), with slab residency and
queue enabled, measured decode 16.26 t/s at 2K, 16.14 at 8K, 14.66 at 32K
(512/128 generated tokens). These are integration observations, not isolated
gains attributable to one PR.

### Upstream sync benchmarks (M5 Max, 128 GiB, V4.1 Flash 1017 Q2, SSD streaming)

From `.agents/tasks/upstream-sync-report.md`, `--ssd-streaming --ssd-streaming-cache-experts 40GB`, ctx 2048/4096/8192, 64 gen tokens, 2 runs per build, interleaved:

| ctx | metric | main r1 | main r2 | upstream r1 | upstream r2 | merged r1 | merged r2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | decode | 13.03 | 12.50 | 15.44 | 17.72 | 16.31 | 14.98 |
| 4096 | decode | 13.51 | 13.01 | 16.25 | 18.40 | 16.65 | 16.05 |
| 8192 | decode | 12.78 | 14.77 | 15.77 | 18.01 | 16.84 | 16.18 |
| 2048 | prefill | 132.52 | 115.83 | 102.42 | 123.58 | 107.33 | 97.51 |
| 4096 | prefill | 113.66 | 109.91 | 96.88 | 115.47 | 111.62 | 89.09 |
| 8192 | prefill | 188.35 | 210.30 | 184.83 | 223.32 | 201.11 | 171.90 |

Means: **decode main 13.27, upstream 16.93, merged 16.17 tok/s**; **prefill main 145.1, upstream 141.2, merged 129.8 tok/s**. Compressed KV: main/merged 15.3/19.5 MB packed rows; upstream 24.1/37.2 MB f32 rows.

Takeaways: merged decode is ~+22% over our main (16.2 vs 13.3), ~4.5% below plain upstream on average but within run-to-run spread (upstream 15.4 vs 17.7 at 2048), so not a proven regression. Prefill is within noise. The suspected cause: our packed/fp16 compressed rows vs upstream's f32-only fused decode staging kernel; a `DS4_V41_COMP=f32` check gave 15.3/17.3/16.0 tok/s — inside noise, unconfirmed.

### Q2 chase (M5 Max, 128 GiB, V4.1 Flash 1017 Q2, 40GB cache)

From `.agents/tasks/q2-chase/results.md`, baseline `ds4-bench` (64 gen, ctx 2048/4096/8192, step-mul 2, 6 pooled runs):

| ctx | decode mean | sd | range | prefill mean | sd | range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 14.84 | 4.12 | 6.89..17.33 | 125.9 | 12.4 | 115.7..149.2 |
| 4096 | 17.59 | 0.85 | 16.20..18.59 | 112.2 | 16.2 | 81.7..128.7 |
| 8192 | 16.67 | 0.99 | 14.68..17.30 | 215.7 | 10.0 | 200.0..225.5 |

Noise floor: A vs B of the identical binary differed up to 16% (2048 decode cold outlier), ~7% at 4096/8192 decode, ~6% prefill. Treat deltas under ~7% (decode 4096/8192) and ~15% (prefill, 2048 decode) as noise.

**Cache-size sweep (final ds4-bench, 3 rounds interleaved 10/20/30/40/50GB):**

| cache | dec 2048 | dec 4096 | dec 8192 | pre 2048 | pre 4096 | pre 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10GB | 9.92 | 10.29 | 9.54 | 139 | 131 | 236 |
| 20GB | 11.27 | 11.68 | 11.04 | 126 | 124 | 223 |
| 30GB | 13.17 | 14.45 | 14.13 | 119 | 120 | 226 |
| 40GB | 16.63 | 17.99 | 17.48 | 122 | 112 | 223 |
| 50GB | 19.80 | 20.45 | 19.99 | 123 | 111 | 212 |

Decode scales near-linearly with cache (~+3 tok/s per 10GB from 20GB up, outside noise between every step ≥20GB). Prefill is flat (inside noise).

**Final predicted rates (M5 Max, 1017 Q2, 40GB cache, final branch):**

| Context | Decode | Prefill |
| --- | ---: | ---: |
| 2048 | ~16.6-17 tok/s | ~120-130 tok/s |
| 4096 | ~17.5-18 tok/s | ~112-120 tok/s |
| 8192 | ~17-17.5 tok/s | ~215-230 tok/s |

Everyday: decode **~17-18 tok/s** warm cache (~12-13 tok/s first 20-30 s cold), prefill **~110-130 tok/s** short prompts, **~200-230 tok/s** long prompts.

**Memory:** RSS is cache + ~2.8 GiB. Free% min 58/51/42/36/28 at 20/30/40/50/60GB. Pressure stays normal, swapouts 0 at every size. Under an incompressible hog, macOS reached warn after +27-29 GiB (30GB cache) or +22-24 GiB (40GB cache) of new app memory; decode slowed 14% (30GB: 11.69→10.00) and 11% (40GB: 12.68→11.29); prefill unchanged; no swap; ds4 never failed.

**Q2 chase summary:** two upstream fixes kept (#1125 expert-cache race/leak, #1241 ragged-tail compressor replay), both correctness-only, no speed/memory change outside noise. Four candidates tried and reverted: #1321, #1033, #1010 (no measurable win), plus residency-set flag #1332/#931 (cannot affect streaming mode). #1234/#1236 already in tree. #1119 is an issue, not a PR. Greedy output byte-identical to baseline on every gate (sha prefix `74ba145e8d3322b4`). Net: quality unchanged, desktop usability unchanged, speed unchanged. The real lever is expert cache size, trading decode speed against free RAM. Speed gains from the crawled PRs are not available on this config.

### Hotlist seeding (M5 Max)

Seeding the V4.1 expert cache from the recorded hotlist raised steady decode
of a 64-token prompt from **19.8 to 26.7 tokens/s** on an M5 Max, with
byte-identical greedy output. The seed fills the budget once, roughly seven
seconds of sequential reads.

### SSD streaming reference (M5 Max, 128 GB)

From the fork's `docs/SSD_STREAMING.md`:

| Model | Initial prefill | Continued prefill | Generation after each |
| --- | ---: | ---: | ---: |
| GLM 5.3 Flash Q4_K, 177.77 GiB | 121 t/s | 104 t/s | 11.9 / 14.9 t/s |
| DeepSeek Flash Vision Exp MXFP4, 145.26 GiB | 300 t/s | 263 t/s | 11.9 / 19.3 t/s |

September 6, 2026. GLM used a 2K prompt and a 1K append; DeepSeek used 8K
and a 4K append. Both generated 128 tokens at each frontier. DeepSeek's latest
run uses an 86.2 GiB expert cache and updated eviction priorities; it is not
directly comparable to the earlier 64-token measurement.

Full GLM 5.3 IQ2_XXS (196.58 GiB) with an 8K context and a 61.35 GiB
effective expert cache: a 16-token append fell from 30.8 to 2.9 seconds;
generation afterward rose from 4.09 to 5.11 t/s (three-run medians, 64
generated tokens). All compared logits and generated text were identical.

### Two-Mac TP (RDMA)

The fork's README records a two-Mac TP table (after the TensorOps routed
GEMM and queue keepalive):

| Metric | Coordinator | Worker |
| --- | ---: | ---: |
| decode, 128-token context | ~47-48 t/s | ~11 t/s |
| decode, 2048-token context | ~48 t/s | |
| prefill | ~250 t/s at 128 tokens, ~850 t/s at 2048 | ~10 t/s |
| startup | ~10 s per Mac (pins its shard) | |

These are fork-specific two-Mac numbers, not upstream single-host baselines.

### What the fork does not claim

The fork's own docs are explicit about limits:

- The decode-queue gain is measured on one host (M2 Ultra) with two
  observations per arm; it is not a release median or cross-device estimate.
- The hotlist win is measured on an M5 Max for a short prompt, not every
  workload.
- The full `test-deepseek41-metal` suite fails in the upstream router test
  at `tests/test_deepseek41_metal.c:105`; the fork does not hide it.
- CUDA/ROCm hardware and full legacy `make test` were not run for the
  focused V4.1 results.
- The combined integration tree's numbers are not isolated PR gains.

### Project Century: wide speculative verification (development branch, not deployed)

Project Century lifts the 8-row limit on DSpark verification so prompt-lookup
drafts of copied code can run up to 63 tokens per cycle. Build it with:

```sh
make CFLAGS="-O3 -ffast-math -mcpu=native -std=c99 -DDS4_VERIFY_WIDTH=64"
```

The default build keeps 8 rows. The new kernels run only inside a verify step.

**Oracle width sweep (M5 Max, 128 GiB):**

| Rows | tok/s | Prefill t/s | Decode t/s |
| --- | ---: | ---: | ---: |
| 48 | 91.3 | 527 | 587 |
| 64 | 119.6 | 535 | 607 |

Findings: marginal row cost is about 5 ms between 6 and 8 rows, then a cliff
at 9 rows (+94 ms), where the 2-8 row kernels (expert dedup, small-batch Q5_K)
stop applying; beyond the cliff the cost is about 11-12 ms per row until 24
rows, then a second regime from 32 rows (324 ms for 32, 535 ms for 64, about
8 ms per row marginal) where the prefill-class kernels take over. Memory grows
about 1.4 MB per verify row. Widths 9-24 are slower than 8 rows. The oracle
number at 64 rows (119.6) is a ceiling.

**Real drafts: prompt-lookup cap 7 vs 63 (the 8-row limit lifted), edit prompt,
380 tokens, index drafts, 4 alternating pairs, output byte-identical in every
pair:**

| Cap | Decode tok/s (4 runs) | Mean |
| --- | ---: | ---: |
| 7 (current) | 64.9, 65.0, 64.3, 65.0 | 64.8 |
| 63 (64-row verify) | 95.0, 95.9, 98.9, 98.4 | 96.9 (+49%) |

Single runs at caps 15 / 31: 59.9 / 81.5. The linear-cost controller
(`DS4_DSPARK_PLD_CTL=1`) lost at every cap (71-72 tok/s at cap 63) because the
real cost curve is not linear: it needs the measured cost table.

**Wide verify with real drafts across prompts, 3 alternating runs each, 256
tokens, greedy, DSpark, AC power, build `-DDS4_VERIFY_WIDTH=64`:**

| Prompt | cap 7 | cap 63 | cap 63 + controller |
| --- | ---: | ---: | ---: |
| Code edit | 68.9 | 98.7 (+43%) | 93.4 (+36%) |
| Code review (2.9K prompt) | 43.8 | 41.6 (-5%) | 43.8 (0%) |
| JSON tool calls (earlier block) | 57.7 | 57.4 | 57.5 |
| Code generation (earlier block) | 38.6-44.7 | — | — |

Scope: one 1.3K-token edit prompt where the output copies the source. This does
not yet show a general coding gain. Code review loses because long drafts get
rejected.

**Full-context token index (`ds4_tokidx`), commit 0ef2196:**

| Tokens | Index MiB | Build ms | Lookup avg us | Lookup p99 us |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 0.13 | 0.02 | 0.12 | 1 |
| 32,768 | 0.50 | 0.10 | 0.18 | 1 |
| 131,072 | 2.00 | 0.55 | 0.44 | 4 |
| 262,144 | 4.00 | 0.72 | 0.40 | 4 |
| 524,288 | 8.00 | 4.21 | 0.63 | 5 |
| 1,048,576 | 16.00 | 7.52 | 1.38 | 11 |

The legacy scan covers the last 131,072 tokens only. The index covers the whole
session at 16 MiB for 1M tokens. Index memory is 8 bytes per token plus a hash
table. Candidate quality on captured greedy output: on the 1,307-token edit
prompt the index and legacy scan draft nearly identically (98-100% acceptance);
the prompt is short, so the index's gain is long-context only.

Raw data is described in this README and the local benchmark artifacts under
`speed-bench/`; the Century material below is a historical development note,
not a separately maintained release guide.

### GSQ-RCO Coder on M5 Max

These numbers are for the ISTA-DASLab GSQ-RCO Coder (DeepSeek V4.1 Flash 1017),
fully resident on an M5 Max with 128 GiB. Each run is a fresh greedy `--nothink`
process, and each figure is the median of up to three runs, in tokens per second.
"Before" is the previously deployed engine (392b0be); "now" is 291819a.

| Workload | Prompt tokens | Prefill now | Plain decode before | Plain decode now | DSpark decode now |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code edit | 1,307 | 465 | 32.8 | 42.9 | **70.0** |
| JSON tool calls | 88 | 128 | 33.8 | 44.2 | **56.8** |
| Code generation | 69 | 119 | 34.1 | 44.0 | **47.0** |
| Code review | 2,939 | 470 | 32.8 | 42.6 | **44.6** |
| Retrieval, 30K (5/5) | 29,553 | 798 | 32.4 | 42.5 | **49.6** |
| Retrieval, 128K (5/5) | 131,770 | 839 | 32.0 | 41.5 | **55.2** |
| Retrieval, 1M (5/5) | 1,030,254 | 655 | 28.9 | 38.1 | **46.5** |

DSpark uses the `DeepSeek-V4.1-Flash-1017-DSpark-MXFP4` drafter with hybrid
prompt-lookup drafting. The deployed server runs DSpark at a 1M context, with
92 GiB planned. `--quality` output is unchanged.
The GSQ-RCO results below are historical experiment notes; no separate
benchmark guide is currently shipped in this checkout.

### Century / GSQ-RCO branch state

Everything that matters is committed and pushed on
`feature/deepseek-gsq-rco-coder` (`c144900..6add689`: 18 commits, 45 files).
The worktree is `.worktrees/gsq-rco-coder`. A few working files exist only in
`/tmp/century`, which macOS can clear on reboot:

- `tl_agg.py` and `tl_agg2.py` (committed to `speed-bench/` in `f0c0aec`).
- `tl_8.txt`, `tl_9.txt`, `tl_16.txt` (raw timelines, ~26 MB, not committed).
- `ids/`, `w64/`, `first_session/`, `final_wide/`, `draft_bench/` (run logs,
  results already in `docs/data/century/`).
- Scratch outputs, mutation-test copies and `moe.metal.bak`.

Two things to know:

- **A commit I didn't make:** `6a8a622` ("docs: 1M plain decode before/after")
  came from the earlier 1M baseline job. It accounts for the changes to
  the `gsq_rco_bench_final`
  JSON, and the 1M row in the README's Coder table.
- **Untracked leftovers:** the `speed-bench/apple10/gemv_ceiling` and similar
  binaries in the worktree predate this session.

## Everyday use

The binaries are the same as upstream:

```sh
./ds4
./ds4 -p "Explain Redis streams in one paragraph."
./ds4-agent
./ds4-server --ctx 32768
```

The default model is `ds4flash.gguf`, a link updated by main-model downloads.
Pass `-m FILE` to choose explicitly. Commands normally run from the repository
root; use `--chdir /path/to/ds4` when launching elsewhere.

The server listens at `http://127.0.0.1:8000` by default. See
`docs/SERVER.md` for APIs, images, batching, and disk KV caches.

## Detailed guides

The repository ships the following maintained guides:

- `docs/SSD_STREAMING.md` — hotlist seeding, packed expert reads, CUDA
  expert-read policy, M5 Max streaming numbers.
- `docs/V41_1017_JOURNEY.md` — the DeepSeek V4.1 Flash (1017) story end to end:
  upstream sync, the 107.52 GiB cap, the Q2 chase, and the qwen3 ideas report.
  Greedy-verified, with the open decisions. This is a historical engineering
  record, not a promise that every experiment is in the default build.
- `docs/SERVER.md` — live KV rewind, image auto-reduction, 256-image limit.
- `docs/DISTRIBUTED.md` — two-Mac TP/RDMA and pipeline parallelism.
- `docs/PERFORMANCE.md` — upstream baselines and benchmark commands.
- `docs/DGX_SPARK.md`, `docs/CUDA_MULTI_GPU.md` — CUDA and distributed hardware.
- `docs/METAL.md`, `docs/MODELS.md`, `docs/QWEN38_FLASH_NEXT.md`,
  `docs/SPECULATIVE_DECODING.md`, `docs/TESTING.md`, `docs/CLIENTS.md`.
- `docs/ARCHITECTURE.md` and `docs/API.md` — code boundaries and the native
  engine interface.

## Acknowledgements

The fork inherits DwarfStar's debt to **llama.cpp and GGML**. `ds4.c` does not
link against GGML, but it exists thanks to the path opened by that project:
its kernels, quantization formats, GGUF ecosystem, and engineering knowledge.
Some source-level pieces are retained or adapted under the MIT license.

The project is developed with strong assistance from AI coding agents, with
humans leading ideas, testing, and debugging. This is stated openly.

## Status

This fork is beta quality, like upstream. Before releases, a QA run is
expected; instabilities and regressions are possible. For inference correctness
and release checks, read `docs/TESTING.md` and `QA_BEFORE_RELEASES.md`.

## Logo

The DwarfStar logo was designed by hand by Salvatore Sanfilippo, made more
graphical with AI, and manually reworked by Ben Gnomino.
