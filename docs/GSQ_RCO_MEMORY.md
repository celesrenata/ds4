# GSQ-RCO Coder memory

Machine: 128 GiB (hw.memsize 137438953472); `iogpu.wired_limit_mb=120000` was already set before this work (not changed).

Engine plan lines (ds4 "memory: ... planned"), Coder:
- resident model 67.46 GiB (shards 2-5 mapped in place) + manifest 1.5 GiB when it carries the DSpark F16 embedding (68.70 GiB reported).
- ctx 4096: KV 0.33 + buffers 1.76 -> 69.55 GiB. ctx 8192: 71.38 GiB. 32K-class: 77.2 GiB. 256K-class: 79.3 GiB.
- DSpark drafter: +7.48 GiB (80.09 GiB at ctx 8192).
- Engram (103 GiB IQ4_NL) stays on SSD; the page-cache warmer is skipped for the composite.

Production Q2 for comparison: resident 9.37 + expert cache 62.88 + prefill reserve 7.12 + buffers 3.27 = 82.69 GiB planned.

Not yet measured: Metal recommended working set, actual wired peak per run, macOS headroom under desktop load, 512K/1M plans.
