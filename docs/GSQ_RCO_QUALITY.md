# GSQ-RCO Coder quality (preliminary)

Two gates, kept separate.

## Gate 1: does ds4 reproduce the Coder? Mostly yes, one open item
- Same 64 greedy tokens as llama.cpp 786da85 on a short prompt; first-token KL 0.00116.
- Teacher-forced NLL, 2967 tokens: ds4 0.99638 vs llama.cpp 0.99321 (0.3%).
- Expert kernels: about 1e-6 relative error (decode) against float64 gguf-py reference on real experts; mutation-checked.
- Open: at 1.6K-2.9K-token prompts, final-position KL vs llama.cpp is 0.010-0.034, about 10x llama.cpp's own prefill-vs-decode KL (0.0023). Not explained.

## Gate 2: is it a good mastermind? Not established
Harness: `tests/gsq_rco_mastermind_eval.py` (11 mechanically scored items: JSON planning, tool selection, delegation, contradiction detection, bug finding, security, NixOS, Kubernetes, 3 non-coding). Greedy, reasoning_effort medium, same branch server binary for both models. Raw: `docs/data/eval/`.

| Run | Q2 (production checkpoint) | Coder |
|---|---|---|
| Loop guard on (default server behaviour) | 10/11, 118.8 s | 9/11, 56.0 s |
| Loop guard off (`DS4_LOOP_GUARD=0`), checker v2 | 11/11 | 10/11 |

- Coder failure with guard off: Kubernetes PodDisruptionBudget question: 2642 tokens of wandering reasoning, answered "Replica". This is the kind of out-of-domain knowledge the pruned Coder may have lost; one item is not proof.
- Per-item latency (guard off): the Coder is 1.4-8x faster on 9 of 11 items (e.g. tool_read 2.7 s vs 21.2 s; Q2 times include cold expert-cache misses), slower on the item it failed.
- Checker v2: the first planning checker wrongly took "Add migration and API tests" as the endpoint task and required a direct edge; it failed a correct Coder plan. Fixed for both models (excludes test tasks, follows transitive deps) after inspecting that output. Q2 passes under both versions.
- **Finding for production:** the server's repetition guard (fork 1334aa8: any 4-token phrase 5 times within 256 tokens) aborted JSON-planning reasoning in **both** models (finish=error). It likely also hits production structured-output requests. Not changed here.

11 items, one seed, no real Menagerie traces: this does not support a quality claim either way.

## Classification (as of this branch)
- Implementation: CONDITIONAL GO (faithful by NLL and generation parity; long-prompt KL gap open).
- As experimental OmniRoute backend: CONDITIONAL GO (API, cache isolation, 1M context retrieval verified; deployment not applied).
- As default mastermind replacing Q2: NO-GO until evaluated on real Menagerie workloads with a larger, held-out set.
