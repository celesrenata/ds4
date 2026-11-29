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
