# GSQ-RCO Coder engineering journey

## 2025-11-27 Provenance audit
- Checkout at start: `/Users/celes/sources/celesrenata/ds4`, branch `v41-1017-upstream`, HEAD `b99be0c`. This is NOT the reference commit lineage: `e61b719` (packed-expert redirect) is not an ancestor of it. Branch has 9 commits the fork lacks; the fork has 61 commits it lacks (merge-base `b3f5018`).
- `e61b719` is on `origin/main` and `v41-1017-fork`. Chosen base: `v41-1017-fork` tip `1334aa8` (contains `e61b719`). Reversible: the worktree is separate and the original checkout is untouched.
- Untracked in the original checkout: `.agents/`, `.worktrees/`, `result`, three test binaries. Nothing modified or reset.
- Remotes: origin (celesrenata), upstream/antirez, argonaut, lukeck.
- Hardware: 18 cores, hw.memsize 137438953472 (128 GiB). Metal working-set, wired limit, bandwidth, SSD figures not yet measured.
- Models: `gguf/*.gguf` in the repo are symlinks into `/Users/celes/ai/models/deepseek-v4-gguf/`, which does not exist. Production model location is unresolved.

## 2025-11-27 Checkpoint facts
- HF revision `54229d38d588a66d1c6cff08af7b281b9326c656`. Five backbone files exist (named of-00006); the sixth shard is the Engram file under another name. See design.md section 1.
- Downloaded so far: shard 1 (5.78 MB) and README to `/Users/celes/ai/models/deepseek-1017-coder/`.
- Finding: existing loader hard-codes 384 experts; Coder (192) cannot load without T6.
