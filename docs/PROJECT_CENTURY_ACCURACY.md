# Project Century accuracy

[Overview](PROJECT_CENTURY.md)

What has been verified about the correctness of the Century changes, and what has not.

## Output identity

Greedy output was compared byte for byte (MD5 of the generated text) between configurations in every benchmark block.

| Comparison | Prompts | Result |
|---|---|---|
| Session index vs the old 131K search | code edit | identical |
| GPU winner pick on vs off | code edit | identical |
| Guesses up to 7 vs up to 63 vs controller | code edit, JSON, generation | identical in every block (after the kernels were limited to verify steps) |
| Deployed 291819a vs Century | code edit, JSON, generation, 30K, 128K | identical |
| Deployed 291819a vs Century | code review | differs |

Oracle checks at every width from 2 to 64 accepted every guessed token. Each guess was the greedy output of ordinary decoding, so at those widths the wide check picked the same top token as ordinary decoding at every position of the run (one prompt, 320 tokens).

### The code review difference

The review output already differs between ordinary decoding and DSpark with guesses up to 7 (the deployed build's setting; its output hash matches the deployed build's) at character 215, because the batched check adds numbers in a different order than one-token decoding. Century changes it again at character 668 ("left uninitialized/undefined" vs "left uninitialized/never maintained"). Both are rewordings at a near tie, where two continuations score almost the same and a rounding difference flips the choice. This is the same class as the near tie on this prompt documented in `docs/GSQ_RCO_JOURNEY.md`.

It has not been shown with a logit comparison (the gap between the two top scores at that position). Until then it is a plausible explanation, not a proven one.

## Kernel-level checks

| Kernel | Reference | Error |
|---|---|---|
| `kernel_ds4_q5_K_coop_wide`, 9-64 tokens | one-token Q5_K kernel, synthetic weights | 2.3-3.3e-4 relative RMS; the existing 2-8 token kernel is 2.4e-4. Both use half-precision weights, like prefill. Not used under `--quality`. |
| Grouped experts, 24-token batch | float64 dequantized reference on real Coder experts (IQ1_M, IQ2_XS, IQ2_XXS) | 1.1-1.9e-6 relative |
| `kernel_ds4_argmax_rows` | CPU argmax with strict float rules | exact on ties, NaN, all-low rows and the vocabulary tail |

Mutation checks (a deliberate bug must fail the test): ignoring the token-group offset in the grouped experts fails all four 24-token cases (errors 5-12.5); breaking the index's rewind or letting it match itself fails `test_tokidx`.

## Preserved

- `--quality` mode does not use either new kernel.
- With the default build (width 8) no Century kernel runs.
- Retrieval: 5/5 at 30K, 128K and 1M (1,030,254 tokens) with the width-64 build.
- The target checkpoint is unchanged.

## Not verified

- **The KL gap against llama.cpp.** The Coder quality report (`docs/GSQ_RCO_QUALITY.md`) found final-position KL divergence against llama.cpp of 0.010-0.034 on 1.6K-2.9K-token prompts, about ten times llama.cpp's own prefill-vs-decode difference. Century did not investigate it. It is still open.
- **Teacher-forced comparison of the wide check.** No comparison yet of the wide check's scores against one-token decoding at every position over a long run.
- **Rejection at every position.** No tests that reject the guess at each position and then compare the following output with a run that never saw the rejected tokens. The same goes for compression boundaries, ring wraps, cancellation and rewind.
- **Sampling.** All measurements are greedy. Prompt lookup is skipped under `--mtp-exact-sampling`; sampled decoding with wide checks has not been tested.
- **Real workloads.** No Menagerie or OmniRoute traffic has been run against the width-64 build.
