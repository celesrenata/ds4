# Project Century journey
## 2025-11-28 Start
- Worktree `.worktrees/gsq-rco-coder`, base `c144900`. The model is single-process: a long-context baseline job from the previous project held it, so GPU work waited and CPU-only work went first.
- Added `ds4_tokidx` (full-context 4-gram chain index, exact rewind, longest-run ranking) and wired it into `ds41_pld_propose` (`DS4_DSPARK_PLD_INDEX=0` restores the legacy scan). Not yet measured end to end on the GPU.
- Built `tests/pld_replay.c`, an offline replay over captured greedy output. Result: row cost is the controlling variable for code edits (see the benchmarks page).
## 2025-11-28 CPU-only work while the GPU was busy (nothing below has run on the model)
- `ds4_specctl` adaptive draft-length controller (opt-in `DS4_DSPARK_PLD_CTL=1`); offline replay shows no loss to plain decode and gains once verify rows are cheap. Cost constants are placeholders until the width curve is measured.
- Width audit (`docs/PROJECT_CENTURY_ARCHITECTURE.md`): rollback state scales linearly; predicted blockers above 8 rows are the dedup expert kernel, the HC expand matmul, the 2-8 row Q5_K kernels and the per-row logits readback.
- GPU row argmax (`kernel_ds4_argmax_rows`, opt-in `DS4_VERIFY_GPU_ARGMAX=1`): compiled, test written, not run.
- Open on first GPU session: index and controller end-to-end output identity, argmax test, width sweep, baseline traces.
## 2025-11-28 Wide verify kernels
- The encoder timeline (needs a file path, not `1`) attributed the 9-row cliff to dense Q5_K and routed experts falling off their 2-8 row kernels.
- Added the wide cooperative Q5_K kernel and token-chunked grouped experts, both scoped to verify steps. The oracle ceiling at 64 rows rose 119.6 -> 135.6 tok/s; 9-28 rows went from 45-69 to 75-90 tok/s. Real prompt-lookup drafts on the edit prompt reached 97-106 tok/s at cap 63 (cap 7: 68-71).
- Mistakes caught on the way: the CLI streams text to stderr, so log fields must be matched by pattern, not position (fixed in the sweep script); an unscoped first version changed prefill numerics.
- Still open: review prompts lose 2-7% at cap 63 (long drafts rejected); the controller recovers most of it but costs 8% on edits. Wide verify is a compile-time width (`-DDS4_VERIFY_WIDTH=64`); the default build is still 8.
