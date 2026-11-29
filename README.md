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

The fork's `docs/GLM_DISABLED.md` explains exactly what is switched off
(model dispatch, GLM config validators, GLM-only test targets) and how to
restore it.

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
measured gains, as recorded in its commits and docs, are:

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

The fork keeps the upstream guides, with fork-specific additions:

- `docs/GLM_DISABLED.md` — what is switched off and how to re-enable GLM.
- `docs/SSD_STREAMING.md` — hotlist seeding, packed expert reads, CUDA
  expert-read policy, M5 Max streaming numbers.
- `docs/SERVER.md` — live KV rewind, image auto-reduction, 256-image limit.
- `docs/DISTRIBUTED.md` — two-Mac TP/RDMA and pipeline parallelism.
- `docs/PERFORMANCE.md` — upstream baselines and benchmark commands.
- `docs/METAL.md`, `docs/MODELS.md`, `docs/QWEN38_FLASH_NEXT.md`,
  `docs/SPECULATIVE_DECODING.md`, `docs/TESTING.md`, `docs/CLIENTS.md`.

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
