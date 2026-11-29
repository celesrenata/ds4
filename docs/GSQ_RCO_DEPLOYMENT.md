# GSQ-RCO Coder deployment (experimental backend)

Status: **deployed 2025-11-28 in the existing slot** (user decision: replace the Q2 server in place, no separate backend). The "Proposed additions" section below is the unused alternative.

Current configuration (flake `modules/shared/deepseek-v4-packages.nix`, `modules/darwin/deepseek-v4-server.nix`):
- `ds4Coder` is this branch at 291819a (fetchFromGitHub; previously 392b0be).
- The launchd agent `com.celes.deepseek-v41-1017-server` runs the wrapper `deepseek-v41-coder-server`:
  - port 8085, ctx 1048576, no SSD streaming;
  - DSpark on (`--mtp-model ~/ai/models/ds4/DeepSeek-V4.1-Flash-1017-DSpark-MXFP4.gguf --dspark`);
  - `DS4_LOOP_GUARD=0`;
  - KV dir `~/ai/kv-cache/deepseek-v4.1-flash-1017-gsq-rco-coder` (60 GiB cap).
- No `--batched-session`: the server's batched decode loop has no DSpark path, so speculation needs the single resident session. Concurrent requests queue (two parallel requests both completed in testing).
- 92.12 GiB planned at ctx 1048576 (drafter 7.48 GiB).
- To return to plain decode, drop `--mtp-model`/`--dspark` and restore `--batched-session 1`.

1M gate on the deployed build and settings (291819a, DSpark, ctx 1048576), 2025-11-28: 1,030,254-token retrieval prompt, 5/5, prefill 649.6 tok/s, decode 46.5 tok/s, peak process footprint 17.1 GB plus mapped weights.

Server-side decode with DSpark (server log, 256 tokens): code edit 72.7 and 73.7 tok/s, JSON tool calls 58.6 tok/s.

Verified after `darwin-rebuild switch`: `/v1/models` on 8085 reports the Coder; context buffers 16.3 GiB at ctx 1048576; process footprint 13 GB plus mapped weights; system memory 34% free. Chat via 8085, via local-model-proxy :7777 (`ds4-deepseek-v41`), and via OmniRoute :20128 (`llamacpp/ds4-deepseek-v41`, tool call returned in 2.2 s) all work.

Rollback: set the agent `command` back to `deepseek-v41-1017-server` (comment in modules/darwin/deepseek-v4-server.nix) and switch. The Q2 model, wrapper and 168 GB KV cache are untouched.

## Current production path (verified 2025-11-28, read-only)

```
Menagerie -> OmniRoute :20128 (connection "stabulous-m5max", provider llama-cpp,
             baseUrl http://127.0.0.1:7777/v1, default model ds4-deepseek-v41)
          -> local-model-proxy :7777 (~/.config/local-model-proxy/models.json, home-manager)
          -> backend "deepseek-v41-1017": launchd gui/$UID/com.celes.deepseek-v41-1017-server
             http://127.0.0.1:8085/v1, coexist=true, max_concurrent=2,
             upstream_model deepseek-chat (thinking off), model_names ds4-deepseek-v41-1017, deepseek-v4.1-flash-1017, ds4-deepseek-v41,
             deepseek-v4.1-flash-1017-gsq-rco-coder, ds4-deepseek-v41-coder, ds4-coder
```

The proxy starts launchd-backed servers on demand and applies its coexistence rules.

## Proposed additions

1. Launch agent `com.celes.deepseek-v41-coder-server` (same shape as the existing one; RunAtLoad **false**, so the proxy starts it on demand):

```
ds4-server --chdir <ds4 share dir with metal/> \
  -m /Users/celes/ai/models/deepseek-1017-coder/ds4-coder-manifest.gguf \
  --host 127.0.0.1 --port 8086 --ctx 131072 --threads 18 \
  --kv-disk-dir /Users/celes/ai/kv-cache/deepseek-v41-coder --kv-disk-space-mb 102400
```

   Use a **separate** `--kv-disk-dir`: a server deletes cache files from another model when it meets them (measured).
   No `--ssd-streaming`. (This unused proposal predates the DSpark speedups; the deployed slot now runs DSpark.)

2. local-model-proxy backend entry:

```json
"deepseek-v41-coder": {
  "type": "launchctl",
  "service": "gui/$UID/com.celes.deepseek-v41-coder-server",
  "base_url": "http://127.0.0.1:8086/v1",
  "health_url": "http://127.0.0.1:8086/v1/models",
  "startup_timeout": 900,
  "coexist": false,
  "max_concurrent": 1,
  "upstream_model": "deepseek-v4.1-flash-1017-gsq-rco-coder",
  "model_names": ["ds4-deepseek-v41-coder", "deepseek-v4.1-flash-1017-gsq-rco-coder"]
}
```

   `coexist: false`: the Coder (69-80 GiB planned) and the Q2 server (about 83 GiB planned) must not be resident together. Confirm the proxy's eviction semantics for `coexist` before relying on this (not verified).

3. OmniRoute: no new connection is needed; `stabulous-m5max` passes model names through (`passthroughModels: true`). Clients select the Coder by requesting `ds4-deepseek-v41-coder`. Keep `ds4-deepseek-v41` (the default model) pointing at the Q2 backend until the quality gate passes.

## Switching and rollback

- Switch: request `ds4-deepseek-v41-coder`; the proxy stops/starts backends.
- Manual stop of a server: `launchctl bootout gui/501/<label>`; restore: `launchctl bootstrap gui/501 ~/Library/LaunchAgents/<label>.plist`. A plain SIGTERM is undone by KeepAlive.
- Rollback: remove the backend entry and agent from the Nix config and rebuild. The Q2 checkpoint, binary (`ed0accc`) and launch agent are untouched by this branch.

## Binary

The branch binary also serves the production Q2 checkpoint (verified end to end with SSD streaming). Until the remaining regression targets run, keep production on `ed0accc` and use the branch binary only for the Coder agent.
