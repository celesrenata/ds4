# Project Century journey
## 2025-11-28 Start
- Worktree `.worktrees/gsq-rco-coder`, base `c144900`. The model is single-process: a long-context baseline job from the previous project held it, so GPU work waited and CPU-only work went first.
- Added `ds4_tokidx` (full-context 4-gram chain index, exact rewind, longest-run ranking) and wired it into `ds41_pld_propose` (`DS4_DSPARK_PLD_INDEX=0` restores the legacy scan). Not yet measured end to end on the GPU.
- Built `tests/pld_replay.c`, an offline replay over captured greedy output. Result: row cost is the controlling variable for code edits (see the benchmarks page).
