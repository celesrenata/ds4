# GSQ-RCO Coder long context

Probe: `tests/gsq_rco_context_probe.py` (real ds4 sources as haystack; rule at the start, constants at 25/50/75% depth, a near-duplicate decoy symbol, a value superseded later in the context; exact-match scoring of 5 answers). One prompt per size, seed 7, greedy, `--nothink`, 120 output tokens, ctx = 1.25 x target + 4096. Engine 42df950 (8K..256K rows: before the TensorOps expert change, ac4835f-era kernels plus batched attention output).

| Prompt tokens | Score | Prefill tok/s | Decode tok/s | Planned memory |
|---|---|---|---|---|
| 7,243 | 5/5 | 417 | 31.8 | 72.9 GiB |
| 29,553 | 5/5 | 539 | 30.2 | 77.2 GiB |
| 64,289 | 5/5 | 540 | 30.9 | 77.5 GiB |
| 131,770 | 5/5 | 577 | 33.3 | 78.1 GiB |
| 259,760 | 5/5 | 535 | 29.6 | 79.3 GiB |

With TensorOps experts (42df950): 29,553 tokens 745 tok/s (5/5), a later repeat 707 tok/s.

Caveats: one seed per size; the probe tests retrieval and one contradiction, not long-horizon reasoning. Prefill throughput is the whole-prompt average; per-segment throughput is not yet recorded. The ds4 graph's planned memory is dominated by fixed buffers; compressed attention state grows slowly (about 1.8 GiB from 64K to 256K). Measured peak RSS excludes the mapped weights.
1M gate on engine 291819a with DSpark (the deployed settings), ctx 1048576: 1,030,254 tokens, 5/5, prefill 649.6 tok/s, decode 46.5 tok/s, 92.12 GiB planned. The same build without DSpark measured 29,553 tokens at 798 tok/s and 131,770 tokens at 839 tok/s (5/5 both; docs/GSQ_RCO_BENCHMARKS.md).
Plain decode at ctx 1048576 on the same 1,030,254-token prompt: 392b0be 5/5, prefill 595.1, decode 28.9 tok/s; 291819a 5/5, prefill 655.3, decode 38.1 tok/s (84.64 GiB planned both).
