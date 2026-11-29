# Project Century benchmarks

[Overview](PROJECT_CENTURY.md)

Machine: Apple M5 Max, 40-core GPU, 128 GiB, macOS 27.2.1, on AC power for every run listed. Model: GSQ-RCO Coder through the composite manifest, with the `DeepSeek-V4.1-Flash-1017-DSpark-MXFP4` drafter. Every run is a fresh process, greedy, `--nothink`. Raw data is in `docs/data/century/`.

## How to read these numbers

- **Real drafts** are what users get: guesses come from prompt lookup or the neural drafter, and some are wrong.
- **Oracle drafts** come from a saved greedy run, so every guess is right. They show the fastest the checker can go at a given width. They are never production numbers.
- **Offline replay** estimates speed from a cost model on saved output. It guided the work; it is not a measurement.
- Background load on this machine moved results by up to 12% between sessions. Only compare numbers measured in the same block.

## 1. Final comparison: deployed build vs Century

Run on 2025-11-29 with `speed-bench/century_draft_bench.sh`. The deployed build (`291819a`, 8-token checks, guesses up to 7) and Century (`e55f7af` built with width 64, guesses up to 63, controller off) ran alternately. The production server and proxy were stopped. A background test suite used about one core throughout, so the deployed build ran about 10% below its README figures. The deployed build was not rerun at 1M because the README already has it (46.5 tok/s, 5/5). Raw: `draft_bench_2025-11-29.jsonl`.

| Prompt | Deployed decode (median; runs) | Century decode (median; runs) | Prefill, deployed / Century | Retrieval | Output |
|---|---|---|---|---|---|
| Code edit, 1,307 tokens | 62.1 (65.3, 57.9, 62.1) | **95.1** (98.5, 87.1, 95.1) | 438 / 443 | | identical |
| JSON tool calls, 88 | 53.7 (55.8, 50.2, 53.7) | 51.3 (50.5, 51.3, 53.8) | 135 / 133 | | identical |
| Code generation, 69 | 41.2 (38.6, 41.2, 44.7) | 39.1 (38.4, 41.7, 39.1) | 124 / 125 | | identical |
| Code review, 2,939 | 39.0 (45.4, 36.3, 39.0) | 35.9 (39.2, 34.4, 35.9) | 430 / 424 | | differs |
| 30K retrieval, 29,553 | 45.1 (45.2, 45.1) | 45.3 (45.6, 45.0) | 671 / 678 | 5/5, 5/5 | identical |
| 128K retrieval, 131,770 | 50.7 | 48.2 | 735 / 736 | 5/5 | identical |
| 1M retrieval, 1,030,254 | | 44.0 | / 586 | 5/5 | |

- Code edits are 53% faster with byte-identical output.
- JSON, generation and the retrieval answers produce no long guesses, so both builds do the same work. Their 1-8% differences are smaller than the spread between runs of one build.
- Code review is the one consistent loss (it lost in every block): long guesses are made and then rejected, and a wide check costs more than a narrow one. Its output differs at a near tie, where two continuations score almost the same (see [accuracy](PROJECT_CENTURY_ACCURACY.md)).
- Peak memory outside the mapped weights: Century uses 80-85 MB more on short prompts (618 vs 536 MB on the edit prompt), the same at 30K and 128K, and 5.7 GB at 1M.

## 2. How fast the checker is at each width (oracle drafts)

Edit prompt, 320 generated tokens, one run per width, every guess right. "Check" is the time for one verification pass.

| Tokens per check | Before: tok/s | Before: check ms | After: tok/s | After: check ms |
|---|---|---|---|---|
| 1 (no speculation) | 45.1 | | 43.8 | |
| 2 | 48.5 | 41 | 50.6 | 39 |
| 4 | 57.3 | 70 | 60.4 | 66 |
| 8 | 74.0 | 108 | 76.3 | 105 |
| 9 | **44.7** | **202** | 75.1 | 120 |
| 12 | 55.5 | 218 | 82.0 | 146 |
| 16 | 60.2 | 266 | 87.9 | 182 |
| 24 | 69.2 | 348 | 89.1 | 268 |
| 32 | 98.7 | 324 | 105.3 | 304 |
| 48 | 91.3 | 527 | 115.8 | 413 |
| 64 | 119.6 | 535 | **135.6** | 472 |

"Before" is the width-64 build with the old kernels; "after" adds the two new kernels. Raw: `width_sweep_oracle_edit_2025-11-28.jsonl` and `width_sweep_oracle_edit_wide_kernels_2025-11-28.jsonl`.

- Before the fix, a 9-token check cost almost twice an 8-token one, so widths 9-24 were slower than 8.
- After the fix the cost rises steadily: about 9-10 ms per extra token from 8 to 16, about 5 ms per extra token from 32 to 64.
- The ceiling at 64 tokens is 135.6 tok/s. Real prompt lookup reaches about 95-106 on the same prompt because it guesses less than the full width when the copied span ends.

## 3. Why the 9-token check was slow

GPU time per check, split by kernel with the encoder timeline (`DS4_METAL_ENCODER_TIMELINE=FILE`, summed by `speed-bench/tl_agg2.py`): 115 ms at 8 tokens, 224 ms at 9. Raw: `timeline_verify_8_vs_9_rows_2025-11-28.txt`.

| Work | 8 tokens | 9 tokens | Kernel at 9 tokens |
|---|---|---|---|
| Dense Q5_K projections | about 21 ms | 96 ms | the general matrix kernel, which re-reads weights per tile |
| Routed experts | about 46 ms | 67 ms | one pass per token instead of one per expert |
| Everything else | about 48 ms | about 61 ms | unchanged kernels, slightly more work |

Both families had special kernels for 2-8 tokens and nothing between 8 and full prefill sizes.

### New dense kernel: `kernel_ds4_q5_K_coop_wide`

The 2-8 token kernel decodes each Q5_K weight into registers and feeds the matrix units. The wide version keeps up to four 8-token tiles live, so each decoded weight serves 32 tokens. Timed against the kernel it replaces, on synthetic weights with `speed-bench/q5_mt_check.c`:

| Weight shape (in x out) | 9 tokens | 16 tokens | 32 tokens | 64 tokens |
|---|---|---|---|---|
| 4096 x 1024 | 0.034 vs 0.110 ms | 0.032 vs 0.110 | 0.047 vs 0.093 | 0.052 vs 0.113 |
| 5120 x 2304 | 0.045 vs 0.198 | 0.046 vs 0.195 | 0.073 vs 0.137 | 0.133 vs 0.176 |
| 4096 x 129280 (output head) | 1.44 vs 2.69 | 1.47 vs 2.70 | 2.20 vs **1.55** | 4.48 vs **2.33** |

On very wide outputs at exactly 32 or 64 tokens the old kernel is faster, so the engine keeps it there. Error against the one-token kernel is 2.3-3.3e-4 relative RMS, the same as the existing 2-8 token kernel (2.4e-4); both use half-precision weights, like prefill.

### Grouped experts above 8 tokens

The grouped expert kernels read each active expert's weights once and apply them to all its tokens, but they stored at most 8 tokens per expert. They now split an expert's tokens into groups of 8 on a second grid dimension. Check time, oracle drafts:

| Tokens per check | 16 | 20 | 24 | 28 | 32 | 40 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|
| Grouped experts, ms | **186** | **234** | **273** | **314** | 336 | 432 | 512 | 653 |
| Prefill experts, ms | 202 | 260 | 304 | 341 | **307** | **370** | **419** | **484** |

The grouped kernels win through 28 tokens and the prefill kernels from 32, so the default limit is 31.

## 4. Real prompt-lookup guesses at different lengths

All with the width-64 build; only the longest allowed guess differs (`DS4_DSPARK_PLD_MAX`). Means of alternating runs, 256 tokens, unless stated.

| Block | Prompt | Guesses up to 7 | Up to 63 | Up to 63 with controller |
|---|---|---|---|---|
| Old kernels, 4 pairs, 380 tokens | Code edit | 64.8 | 96.9 | |
| Old kernels, 3 runs | Code edit | 68.9 | 98.7 | 93.4 |
| | Code review | 43.8 | 41.6 | 43.8 |
| New kernels, quiet machine, 3 runs | Code edit | 71.5 | **106.1** | 99.0 |
| | Code review | 41.8 | 40.2 | 41.6 |
| | JSON | 56.1 | 56.0 | 56.0 |
| | Generation | 48.0 | 48.1 | 47.8 |
| New kernels, desktop load, 3 runs | Code edit | 67.7 | 97.1 | 89.4 |
| | Code review | 41.4 | 38.6 | 40.6 |
| | JSON | 52.1 | 51.9 | 52.2 |
| | Generation | 42.4 | 41.9 | 42.4 |

Raw: `pld_cap_ab_edit_2025-11-28.txt`, `pld_config_ab_2025-11-28.txt`, `wide_kernels_ab_prefill_unscoped_2025-11-28.txt`, `wide_kernels_ab_scoped_2025-11-28.txt`.

- In the "quiet machine" block the new kernels also ran during the last part of prompt processing. That changed the greedy output of the JSON and generation prompts, so the kernels were restricted to verification afterwards. Its code-edit and review numbers are unaffected.
- Longer guesses help only code edits.
- The controller removes most of the review loss but costs 7-8% on code edits.

## 5. The draft-length controller

The controller (`ds4_specctl`) keeps counts of how often guesses of each length were right, grouped by how long the matching text in the prompt was. It picks the guess length with the most expected tokens per millisecond, using the measured check-time curve from section 2, and guesses nothing when ordinary decoding is faster. It uses only counts, so the same input always gives the same decisions.

- Offline, with a straight-line cost model, it never lost to ordinary decoding and beat every fixed length once extra tokens cost 8 ms or less (raw: `pld_ctl_replay_2025-11-28.txt`).
- On the GPU the straight-line model was wrong: real check time jumps and flattens with width. With the measured curve it is still 7-8% behind always guessing 63 on code edits, because it shortens guesses near the end of a copied span. It stays off by default.

## 6. The session-wide text index

`ds4_tokidx` indexes every 4-token sequence of the session and finds the longest earlier match for the current text. Synthetic code-like token stream with repeated spans, 2,000 lookups at random points in the second half (`tests/test_tokidx bench`, raw `tokidx_bench_2025-11-28.txt`):

| Session tokens | Index size | Build time | Lookup, mean | Lookup, 99th percentile |
|---|---|---|---|---|
| 8,192 | 0.13 MiB | 0.02 ms | 0.12 us | 1 us |
| 131,072 | 2.0 MiB | 0.55 ms | 0.44 us | 4 us |
| 524,288 | 8.0 MiB | 4.2 ms | 0.63 us | 5 us |
| 1,048,576 | 16.0 MiB | 7.5 ms | 1.38 us | 11 us |

The old search covered only the last 131,072 tokens. On the 1,307-token edit prompt both find the same guesses (output identical); the index matters only when the copied text is further back than 131K tokens, which has not been benchmarked.

## 7. Offline estimate that set the target

Before any GPU work, `tests/pld_replay.c` replayed the saved greedy output of the edit prompt and estimated speed as tokens / (25.2 ms per check + cost per extra token x tokens guessed). Raw: `pld_replay_edit_2025-11-28.txt`.

| Cost per extra checked token | Guesses up to 7 | Up to 15 | Up to 31 |
|---|---|---|---|
| 19.5 ms (estimated from the old design) | 47 | 48 | 48 |
| 8 ms | 81 | 88 | 92 |
| 5 ms | 100 | 112 | 120 |

It said 100 tok/s needs each extra checked token to cost about 5-7 ms. After the fix the measured cost is about 5-10 ms per token depending on width, and real code edits reached 95-106 tok/s, consistent with the estimate.

## 8. Runs that do not count

- **2025-11-28, stopped after 9 runs** (`draft_bench_CONTAMINATED_2025-11-28.jsonl`): an 8-process Python job, a test suite, git and a macOS cleanup process were running. Short-prompt prefill fell to 32 tok/s (normally about 120). Do not cite.
- **One block of controller runs**: an empty `DS4_DSPARK_PLD_CTL=` was read as "on" for every configuration. Rerun with explicit values; the rerun is in section 4.
- **First grouped-expert crossover attempt**: the log parser read the wrong fields because generated text shares the error stream. Fixed; section 3 has the corrected numbers.

## Scripts

| Script | Produces |
|---|---|
| `speed-bench/century_draft_bench.sh` | Section 1 |
| `speed-bench/century_width_sweep.sh` | Section 2 |
| `speed-bench/tl_agg.py`, `speed-bench/tl_agg2.py` | Section 3 kernel split, from a timeline file |
| `speed-bench/q5_mt_check.c` | Section 3 dense kernel timings |
| `speed-bench/century_first_gpu_session.sh` | First-session correctness checks |
| `tests/pld_replay.c` | Sections 5 and 7 |
| `tests/test_tokidx bench` | Section 6 |
