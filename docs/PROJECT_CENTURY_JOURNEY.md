# Project Century journey

[Overview](PROJECT_CENTURY.md)

What was done, in order, with the reasoning and the mistakes. Work began from branch tip `c144900` (deployed engine `291819a`).

## 2025-11-28: work without the GPU

The model can only be loaded by one process at a time, and a 1M-token baseline job from the previous project was using it. Work that needed only the CPU went first.

**Session-wide text index.** Prompt lookup searched backward through the last 131,072 tokens on every cycle. `ds4_tokidx` replaces it with a hash-chain index over every 4-token sequence of the session. It can be undone exactly when the session rewinds, and it prefers the earlier match with the longest identical run of text. A fuzz test compares it with a brute-force search over 70,000 cases. It costs 16 MiB at 1M tokens and a lookup takes about 1 microsecond. Commit `0ef2196`.

**What speed would need.** `tests/pld_replay.c` replays saved greedy output of the code-edit prompt. On that prompt prompt lookup was already right 98-100% of the time, and every cycle was full at the 7-token cap. The replay showed that longer guesses would not help at the then-assumed cost per checked token. Reaching 100 tok/s needed that cost to fall to about 5-7 ms. This made checking cost, not guessing, the target.

**Draft-length controller.** `ds4_specctl` decides how long a guess to make from counts of past successes. Offline it never lost to ordinary decoding. It is opt-in.

**Width audit.** Reading the code to find everything sized by the 8-row limit, and predicting what would break above it. The results are in [architecture](PROJECT_CENTURY_ARCHITECTURE.md).

**Measurement hooks.** A compile-time width (`-DDS4_VERIFY_WIDTH`), and an oracle drafter that guesses from saved greedy output, so the checker can be timed with every guess right.

**GPU winner pick.** A kernel that picks each row's top token on the GPU, so the host does not copy 33 MB of scores per check at width 64. Written and committed before it could be tested, and labelled that way.

## 2025-11-28: first GPU session

The 1M job finished and the production server restarted on its own. With the owner's go-ahead it was stopped for the session.

- The GPU winner pick matched the CPU on every test case. The index and the winner pick both left the code-edit output unchanged.
- **First width sweep.** Checking 9 tokens took 202 ms against 108 ms for 8, so widths 9-24 were slower than 8. From 32 tokens the engine switched to its prefill kernels and became faster again, reaching 119.6 tok/s at 64 with oracle guesses.
- **First real result.** Prompt lookup with guesses up to 63 instead of 7 took the code-edit prompt from 64.8 to 96.9 tok/s, output identical.
- **Bug found.** The command-line tool, the server and the agent each held at most 17 accepted tokens (`int toks[17]`), so the first 24-row run guessed at most 16. Now sized from the width.
- **Controller tuning.** With a straight-line cost model the controller lost at every length, because real check time is not a straight line. It now uses the measured curve. It stays 7-8% behind always guessing 63 on code edits and stays off.

## 2025-11-28: removing the 9-token cliff

`DS4_METAL_ENCODER_TIMELINE` writes a per-kernel GPU timeline when given a file path. The first attempt passed `1` and silently wrote a file named `1`. Comparing 8- and 9-token checks showed that two kernel families fell off their 2-8 token versions: dense Q5_K projections (21 -> 96 ms) and routed experts (46 -> 67 ms).

- **Dense projections.** Added `kernel_ds4_q5_K_coop_wide`, the 2-8 token register-decoding kernel extended to four 8-token tiles. It is 2.4-4x faster at 9-24 tokens. At 32 and 64 tokens on the 129,280-row output head the existing kernel was faster, so it is kept there.
- **Experts.** The grouped kernels capped each expert at 8 tokens. Splitting an expert's tokens into groups of 8 on another grid dimension lifted the cap. The prefill expert kernels still win from 32 tokens, so grouped experts stop at 31.
- **A mistake in measuring.** The first crossover numbers were impossible: a 16-token check at 21 ms. The tool prints generated text to the same stream as its timing log, so field positions shifted. Log values are now matched by pattern.
- **A mistake in scope.** The first version also used the new kernels for the last 9-64 tokens of every prompt during prompt processing. That changed greedy output on the JSON and generation prompts in plain decoding. Both kernels now run only inside a verify step, and those outputs match again.
- **Test coverage.** The expert test's 40-token cases were not running the new code: outside a verify step the engine never takes it. A 24-token case run inside verify scope was added. A deliberate bug now fails it.

After both fixes: 9-28 tokens went from 45-69 to 75-90 tok/s (oracle), 64 tokens from 119.6 to 135.6, and real code edits reached 97-106 tok/s at guesses up to 63.

## 2025-11-29: full comparison

The first full rerun against the deployed build was stopped after 9 runs. Other jobs had started on the machine, an 8-process Python study and a test suite, and prompt processing fell to a quarter of its normal speed. Those runs are recorded as invalid.

The rerun was repeated with the local model proxy and production server stopped, so requests could not restart the server mid-run. Both came back automatically at the end. The deployed build was not rerun at 1M, since the README already had that number. The result: code edits 62.1 -> 95.1 tok/s (+53%), no change elsewhere except code review (-8%), retrieval 5/5 at every size. See [benchmarks](PROJECT_CENTURY_BENCHMARKS.md) section 1.

## Where it stands

- The goal of 100 tok/s is met on copy-heavy code edits, on one prompt. It is not met on anything else, because nothing else produces long correct guesses.
- Not deployed. The width-64 build has not run as the server.
- Next candidates: test the server with streaming, tool calls and cancellation at width 64; add rejection-at-every-position tests; stop code review from losing; benchmark real Menagerie edits; investigate the KL gap.
