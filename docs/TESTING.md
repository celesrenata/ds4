# Testing and Development

[README](../README.md) | [Architecture](ARCHITECTURE.md) | [Native API](API.md)

Read [CONTRIBUTING.md](../CONTRIBUTING.md) before proposing an inference change.
The [release QA guide](../QA_BEFORE_RELEASES.md) defines the hardware matrix,
checkpoint-matched quality tests, long-context agent tasks, and speed checks.
It also records which checks were not completed. A smoke test is not full QA.

## Focused checks

Model-free checks include:

```sh
make ds4_test ds4_agent_test test-session-state
./ds4_test --server
./ds4_agent_test
```

On Metal, small GPU tensor tests are available without loading a full GGUF:

```sh
make tests/test_session_state_gpu tests/test_glm53_kda tests/test_mxfp4_metal
./tests/test_session_state_gpu
./tests/test_glm53_kda
./tests/test_mxfp4_metal
```

`make test` also includes model-backed tests. Select the right GGUF and ensure
that it fits before running it; do not accidentally load a large model on a
single device during multi-GPU QA. ROCm has `make test-rocm`.

For the complete target list, use `make help`. The main build variants are:

```sh
make                 # native Metal build on macOS
make cpu             # CPU/reference build
make cuda-generic    # generic CUDA build
make cuda-spark      # DGX Spark-oriented CUDA build
make rocm            # ROCm build where supported
```

The command-line tools expose their own authoritative option groups. Use
`./ds4 --help`, `./ds4-server --help`, `./ds4-agent --help`, or
`./ds4-bench --help` after building instead of relying on an abbreviated copy
of the options in this guide.

Official-vector tests must use continuations from the same checkpoint as the
GGUF. Flash 0731 and Vision Experimental are not interchangeable fixtures.
See [test vectors](../tests/test-vectors/README.md) and
[quality scoring](../gguf-tools/quality-testing/README.md).

## Python and integration tests

These tests are optional and normally require a built binary, a matching model,
or a running server. Run them from the repository root:

| Area | Command | Requirements |
| --- | --- | --- |
| Download/conversion | `python3 tests/test_model_download.py` | network or cached fixtures |
| DeepSeek conversion | `python3 tests/test_deepseek41_conversion.py` | conversion fixtures |
| Vision conversion/reference | `python3 tests/test_deepseek41_vision_conversion.py`; `python3 tests/test_qwen4_vision_ref.py` | matching vision checkpoint/encoder |
| Qwen replay | `python3 tests/test_qwen4_checkpoint_replay.py` | Qwen checkpoint and reference data |
| Server/API | `python3 tests/test_server_batching.py`; `python3 tests/test_web_recovery.py` | `./ds4-server` and an available port |
| Vision server state | `python3 tests/test_server_vision_cache.py`; `python3 tests/test_server_vision_live_state.py` | server plus vision model/fixtures |
| Model rendering | `python3 tests/test_glm_reference_render.py` | matching GLM reference fixtures |

Some test scripts discover optional dependencies themselves. Record skipped
checks and fixture paths; absence of a large checkpoint is not evidence that a
model-backed test passed.

## Model and speculative-test variables

The Makefile defaults are `DS4_TEST_MODEL=ds4flash.gguf`,
`DS4_TEST_MTP=gguf/DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf`,
`DS4_DSPARK_MODEL=ds4flash.gguf`, and
`DS4_DSPARK_SUPPORT=gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf`.
Override them explicitly when testing another checkpoint:

```sh
DS4_TEST_MODEL=/models/flash.gguf make test
DS4_DSPARK_MODEL=/models/flash.gguf \
DS4_DSPARK_SUPPORT=/models/dspark.gguf make dspark-verify-depth
```

Do not use a large model-backed target on a single GPU merely because it builds;
check memory and topology first. DSpark, MTP, CUDA, ROCm, Qwen, and GLM targets
are optional backend-specific checks. `make help` is the current list of
available targets.

## Investigating output

```sh
./ds4 --dump-tokens -p "..."
./ds4 --dump-logprobs /tmp/out.json --logprobs-top-k 20 --temp 0 -p "..."
./ds4 --dump-logits /tmp/logits.json --nothink --prompt-file prompt.txt
./ds4-server --trace /tmp/ds4-trace.txt
```

Token dumps catch template differences without inference. Logits and
continuations help distinguish sampling changes from graph errors. Server
traces include cache and tool-parser decisions. Keep traces private when they
contain real conversations.

## Tools and source references

- [GGUF conversion and quantization](../gguf-tools/README.md)
- [Imatrix collection](../gguf-tools/imatrix/README.md) and
  [calibration corpus](../gguf-tools/imatrix/dataset/README.md)
- [Steering vectors](../dir-steering/README.md)
- [Benchmark scripts and charts](../speed-bench/README.md)
- [Evaluation data and licenses](../EVAL_DATA.md)
- [Session payload implementation](../ds4.c) and
  [cache header definitions](../ds4_kvstore.h)
- [Pipeline protocol](../ds4_distributed.c) and [TP protocol](../ds4_tp.c)

For changes to state handling, cover rewind/replay, save/load, images, and
multiple sessions as well as a fresh prompt. For distributed changes, exercise
both ranks and failures; a local command-parser test is not physical TP QA.
