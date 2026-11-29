<p align="center">
  <img src="logo.svg" alt="DwarfStar logo" width="220">
</p>

# ds4 for the GSQ-RCO Coder on M5 Max

This fork of [ds4](https://github.com/antirez/ds4) runs one model on one machine: the ISTA-DASLab **GSQ-RCO Coder** (a DeepSeek V4.1 Flash derivative) on an **Apple M5 Max with 128 GB**. It serves coding agents through an OpenAI-compatible server, with a context of up to 1M tokens.

The model loads from its original quantized files without conversion or requantization. It runs fully in memory, and speculative decoding (DSpark) makes it faster.

## Speed

Decode speed in tokens per second, deployed engine `291819a`:

| Workload | Plain | DSpark |
|---|---|---|
| Code edit | 42.9 | **70.0** |
| JSON tool calls | 44.2 | **56.8** |
| Code generation | 44.0 | **47.0** |
| Code review | 42.6 | **44.6** |
| 30K-token context | 42.5 | **49.6** |
| 128K-token context | 41.5 | **55.2** |
| 1M-token context | 38.1 | **46.5** |

Prompt processing runs at about 470 tok/s on a 3K-token prompt and 650-840 tok/s on long ones. Details: [benchmarks](docs/GSQ_RCO_BENCHMARKS.md).

## Set up

```sh
make
./download_model.sh ds41f-gsq-rco-coder --dir ~/ai/models/deepseek-1017-coder
python3 gguf-tools/deepseek41_coder_manifest.py ~/ai/models/deepseek-1017-coder \
    ~/ai/models/ds4/DeepSeek-V4.1-Flash-1017-Q1.gguf \
    ~/ai/models/deepseek-1017-coder/ds4-coder-manifest.gguf
```

- The download is about 183 GB.
- The manifest is a small file that points at the downloaded shards, so the weights are not copied.
- The DSpark drafter is a separate 8 GB file: see [converting the V4.1 drafter](gguf-tools/README.md#convert-v41-dspark).

## Run

```sh
./ds4-server -m ~/ai/models/deepseek-1017-coder/ds4-coder-manifest.gguf \
    --mtp-model DeepSeek-V4.1-Flash-1017-DSpark-MXFP4.gguf --dspark \
    --ctx 1048576 --port 8085 --kv-disk-dir ~/ai/kv-cache/coder
```

At a 1M context this plans about 92 GB of memory. Run only one ds4 process at a time. For a quick test without the server: `./ds4 -m ...manifest.gguf -p "..."`.

## Project Century

Project Century is an experimental build that checks up to 64 guessed tokens at once instead of 8. It is not deployed and not yet tested as the server.

Code edit, DSpark, tokens per second:

| | tok/s |
|---|---|
| Deployed build (same session) | 62.1 |
| Century (same session) | **95.1** |
| Century, best real run | **109.9** |
| Century, every guess right (ceiling) | 135.6 |

The ceiling comes from replaying saved output, so every guess is right; real use cannot reach it. Other workloads are unchanged, and code review is about 8% slower. See [Project Century](docs/PROJECT_CENTURY.md).

## Documentation

- [Setup details](docs/GSQ_RCO_CODER.md)
- [Deployment and rollback](docs/GSQ_RCO_DEPLOYMENT.md)
- [Benchmarks](docs/GSQ_RCO_BENCHMARKS.md)
- [Quality](docs/GSQ_RCO_QUALITY.md)
- [Project Century](docs/PROJECT_CENTURY.md)
- [Upstream ds4 README](docs/UPSTREAM_README.md), covering the other models and hardware the engine still supports

## Credits

Built on [ds4](https://github.com/antirez/ds4) by Salvatore Sanfilippo and contributors. ds4 in turn builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) and GGML: quantization formats, kernels and much of the engineering knowledge come from there. MIT license; see `LICENSE`.
