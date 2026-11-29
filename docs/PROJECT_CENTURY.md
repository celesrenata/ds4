# Project Century

Project Century is the effort to push the GSQ-RCO Coder past 100 tokens per second on code editing on an Apple M5 Max, without changing the model's weights or giving up the 1M-token context.

Status: **development branch only, not deployed.** Production still runs engine `291819a`.

## Result so far

Code edits got 53% faster. Nothing else changed speed.

| Workload (DSpark on) | Deployed 291819a | Century | Output |
|---|---|---|---|
| Code edit, 1,307-token prompt | 62.1 tok/s | **95.1 tok/s** | identical |
| JSON tool calls | 53.7 | 51.3 | identical |
| Code generation | 41.2 | 39.1 | identical |
| Code review, 2,939-token prompt | 39.0 | 35.9 | differs at a near tie |
| 30K-token retrieval | 45.1 | 45.3 | identical, 5/5 |
| 128K-token retrieval | 50.7 | 48.2 | identical, 5/5 |
| 1M-token retrieval | not rerun | 44.0 | 5/5 |

Both builds ran alternately in one session on 2025-11-29. That session ran about 10% slow because a test suite was running in the background, so compare the two columns with each other. In quieter sessions the Century build reached 97 to 106 tok/s on the same edit prompt.

The 100 tok/s goal is met only on prompts whose output copies large spans of the prompt. It was measured on one such prompt. Prompts with nothing to copy gain nothing; the small differences on them are within run-to-run noise. Code review is about 8% slower, because long guesses are made and then rejected.

## What changed

Speculative decoding guesses several tokens ahead and checks all the guesses in one pass of the model. The engine already guessed by looking up text in the prompt ("prompt lookup"). For code edits these guesses are almost always right, but the engine could only check 8 tokens at a time.

Century raises that limit to 64:

1. **Wider checks.** A compile-time setting, `-DDS4_VERIFY_WIDTH=64`, sizes every verification buffer for 64 tokens.
2. **Kernels that stay fast above 8 tokens.** Above 8 tokens, two families of GPU kernels fell back to much slower code, so a 9-token check cost almost twice an 8-token one. Two new kernels fix that:
   - a dense-projection kernel that decodes each weight once and applies it to up to 32 tokens;
   - the grouped expert kernels now handle more than 8 tokens per expert.

   Both run only while checking guesses, so prompt processing and ordinary decoding are untouched.
3. **A session-wide text index.** Prompt lookup used to search the last 131K tokens. It now searches the whole session (up to 1M tokens) through an index that costs 16 MiB and answers in about 1 microsecond.
4. **An optional draft-length controller.** It learns how often long guesses are right and picks a length that should give the most tokens per millisecond. It is off by default because it currently costs about 8% on code edits.
5. **A GPU check for greedy guesses.** The GPU can pick each token's winner itself instead of copying every token's scores back. It is correct but showed no measurable speed gain, so it is off by default.

## How to build and run it

```sh
make CFLAGS="-O3 -ffast-math -g -mcpu=native -Wall -Wextra -std=c99 -DDS4_VERIFY_WIDTH=64"
DS4_DSPARK_PLD_MAX=63 ./ds4 -m ds4-coder-manifest.gguf \
  --mtp-model DeepSeek-V4.1-Flash-1017-DSpark-MXFP4.gguf --dspark ...
```

`DS4_DSPARK_PLD_MAX` is the longest prompt-lookup guess; a width-64 build allows up to 63. Without `-DDS4_VERIFY_WIDTH` the build keeps the old 8-token limit and the old behaviour.

### Switches

| Variable | Default | Effect |
|---|---|---|
| `DS4_DSPARK_PLD_MAX` | 7 | Longest prompt-lookup guess (up to width minus 1). |
| `DS4_DSPARK_PLD_INDEX=0` | on | Use the old 131K-token search instead of the session index. |
| `DS4_DSPARK_PLD_CTL=1` | off | Turn on the draft-length controller. |
| `DS4_VERIFY_GPU_ARGMAX=1` | off | Pick greedy winners on the GPU. |
| `DS4_Q5_COOP_WIDE_MAX=8` | 64 | Turn off the wide dense-projection kernel. |
| `DS4_METAL_GRP_MAX_TOKENS=8` | 31 | Limit grouped experts to 8 tokens again. |
| `DS4_CENTURY_ORACLE=FILE` | off | Measurement only: guess from a saved greedy run, so every guess is right. Never production. |

## Tests

| Command | Checks |
|---|---|
| `make test-tokidx` | The text index against a brute-force search, including rewinds; two deliberate bugs are caught. |
| `make test-specctl` | The controller's decisions. |
| `make test-gpu-argmax-rows` | The GPU winner pick against the CPU, including ties and NaN. |
| `make test-metal-coder-experts` | Real experts against a float64 reference, now also for a 24-token batch; a deliberate bug in the new code is caught. |

## Not done

- **Not tested in the server.** All Century measurements used the command-line tool. The width-64 build has not been run as `ds4-server` with streaming, tool calls or cancellation.
- **No rejection tests at every position.** Rollback after a rejected guess is per-token and was audited by reading the code. There are no automated tests yet that reject at every position, across compression boundaries, or across rewinds.
- **The accuracy gap against llama.cpp is not investigated.** See [accuracy](PROJECT_CENTURY_ACCURACY.md).
- **Only one code-edit prompt.** No real Menagerie workloads have been benchmarked.
- **Untouched:** concurrent sessions, a better drafter, prefill speed, JSON and generation speed.

## Documents

- [Benchmarks](PROJECT_CENTURY_BENCHMARKS.md): every measurement, with raw data.
- [Architecture](PROJECT_CENTURY_ARCHITECTURE.md): how the wide check works and what depends on its width.
- [Accuracy](PROJECT_CENTURY_ACCURACY.md): what has been verified and what has not.
- [Journey](PROJECT_CENTURY_JOURNEY.md): what was tried, in order, including mistakes.
