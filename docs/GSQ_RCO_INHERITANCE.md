# What the Coder support reuses, adapts, adds

| Area | Status | Where |
|---|---|---|
| V4.1 graph (HC, attention, compressor, indexer, MoE routing) | reused unchanged | ds4.c ds41_* |
| Expert count | adapted: 192-expert shape selected by `ds4.variant` | config_validate_deepseek41_model |
| Multi-shard loading | added: composite manifest, MAP_FIXED of shards | model_open_composite, gguf-tools/deepseek41_coder_manifest.py |
| Engram hash, history, prefetch, dedup | reused unchanged (metadata proven identical) | ds4_engram.c |
| Engram rows | adapted: per-table row format, IQ4_NL 144-byte rows | ds4_engram.c |
| Engram gate | reused kernel; engram_gate passed as q_norm with ones k_norm (bit-exact) | manifest |
| IQ1_M, IQ2_XS experts | added: decode mv_id, prefill mm_id, TensorOps mm_id | metal/moe.metal, ds4_metal.m |
| Q5_K token embedding | added get_rows kernel | metal/get_rows.metal |
| Q5_K grouped attention output | added dense-quant decode path and batched group-permute prefill path | ds4.c, metal/dsv41.metal |
| BF16 router/compressor/indexer | exact widening in manifest (F32/F16); no BF16 kernels | manifest |
| GGUF geometry | fixed IQ4_NL 32/18 and Q8_1 32/36 (upstream #1095/#1156 class) | gguf_types |
| KV cache | reused; Coder model id 7 | ds4_engine_model_id |
| DSpark | reused; F16 drafter embedding, old-converter compatibility | ds4_deepseek41_dspark.h |
| Server/API | reused; new model id | ds4_server.c |
| SSD expert streaming | untouched; refused for the Coder by existing quant checks; Q2 streaming verified with branch binary | |
| Upstream PR #1291 (IQ1_M) | not imported; implemented locally against ggml formulas and tested | |
