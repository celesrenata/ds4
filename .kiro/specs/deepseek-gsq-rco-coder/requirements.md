# Requirements: native GSQ-RCO Coder support (ISTA-DASLab, revision 54229d38d588a66d1c6cff08af7b281b9326c656)

Terms: "Coder" = ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF. "Engram" = shard 6 (`DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`), exposed in GGUF as PLE.

## R1 Checkpoint acquisition
1.1 WHEN `./download_model.sh ds41f-gsq-rco-coder` runs, THE script SHALL download only shards 00001-00005 and the Engram file at the pinned revision.
1.2 WHEN a file exists with the expected byte length, THE script SHALL skip it. WHEN a download is interrupted, THE script SHALL resume it.
1.3 IF free space is below the remaining download size plus 20 GiB, THEN THE script SHALL abort before downloading.
1.4 THE script SHALL NOT modify downloaded files and SHALL keep them outside Git.

## R2 Multi-shard GGUF loading
2.1 WHEN given shard 00001, THE loader SHALL open shards 2-5 from the same directory and the Engram file as shard 6 (`split.count=6`), without requiring a symlink or a merged copy.
2.2 IF any shard, tensor offset, tensor length, or tensor type is missing or invalid, THEN THE loader SHALL fail with a message naming it. It SHALL NOT coerce types.
2.3 THE loader SHALL preserve original quantized tensor bytes.
2.4 THE inspector SHALL emit a machine-readable manifest (tensor, type, dims, byte length, shard, offset, alignment, expert count/stride, placement).

## R3 192-expert architecture
3.1 THE engine SHALL read `deepseek41.expert_count` (192) and `expert_used_count` (6) from metadata and validate router, expert tensor, and mask shapes against them.
3.2 WHILE the 384-expert DeepSeek models load, THE engine SHALL behave as before (regression gate).
3.3 THE engine SHALL NOT re-apply `expert-selection/*.kept-experts.json` to a checkpoint with compacted router tensors.
3.4 WHERE per-layer expert types differ, THE engine SHALL dispatch by each tensor's own type.

## R4 IQ4_NL Engram
4.1 THE engine SHALL read Engram rows directly from the IQ4_NL file and dequantize only requested rows.
4.2 THE engine SHALL map `engram.token_map`, `ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`, `ple.ngram_size` and `engram.pad_token_id` into the existing hash path, and prove equivalence to the reference with tests.
4.3 WHEN rows lie beyond 4 GiB, THE reader SHALL use 64-bit offsets (tested).
4.4 WHEN speculative tokens are rolled back, THE committed Engram hash history SHALL be unchanged.
4.5 THE existing E4M3/E8M0 row format SHALL keep working.
4.6 THE engine SHALL NOT load the whole table into memory; cache and staging memory SHALL be bounded.

## R5 Quantization kernels
5.1 THE engine SHALL support exactly the tensor types listed by the manifest, each with CPU reference, decode, batched, prefill, and routed-expert paths where the type is used.
5.2 THE test suite SHALL check block geometry (IQ1_S 256/50, IQ1_M 256/56, IQ4_NL 32/18, Q8_1 32/36) and fail on mutated scales, codebooks, strides, signs.

## R6 Correct inference
6.1 WHEN run greedily with no speculation, THE engine SHALL match a trusted Coder reference on first-token logits and a multi-token continuation within a documented tolerance.
6.2 THE backbone SHALL be fully resident, with no backbone SSD streaming in the production profile.
6.3 The existing packed-expert SSD streaming path (e61b719) SHALL keep passing its tests.

## R7 Memory, context, speed
7.1 THE engine SHALL print a measured memory accounting at load and refuse to start when it exceeds the Metal recommended working set minus a configured reserve.
7.2 THE engine SHALL NOT change system wired-memory limits.
7.3 THE engine SHALL validate context at 8K..1M in the stages of the brief, each with real retrieval checks.
7.4 Performance claims SHALL record engine commit, model revision, hardware, config, context, output length, speculative settings, command, and raw data. No claim without a measurement.

## R8 DSpark
8.1 THE engine SHALL measure DSpark acceptance against the Coder target before enabling it by default.
8.2 WHEN greedy, speculative output SHALL equal plain output; rejected drafts SHALL leave attention, indexer, Engram, and token state unchanged.

## R9 Cache and API
9.1 Cache keys SHALL include model id, revision, quantization, tokenizer, runtime settings, and prefix tokens. A Coder cache SHALL be rejected by the Q1 model and the reverse.
9.2 THE server SHALL expose model id `deepseek-v4.1-flash-1017-gsq-rco-coder` with existing API behavior unchanged.
9.3 THE Coder SHALL NOT replace the production Q1 mastermind until a quality gate passes. Rollback SHALL be documented.

## R10 Quality gate
Numerical fidelity (R6) and workload suitability (Menagerie tasks vs Q1) are separate gates. Final status is GO, CONDITIONAL GO, or NO-GO, with evidence.
