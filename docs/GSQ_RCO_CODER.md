# Running the ISTA GSQ-RCO Coder on ds4 (Metal)

Status: experimental. Correct text generation and reference parity demonstrated at short and ~3K context. Not production-ready (see docs/GSQ_RCO_JOURNEY.md, "Open").

1. Download (about 183 GB, pinned revision): `./download_model.sh ds41f-gsq-rco-coder --dir /Users/celes/ai/models/deepseek-1017-coder`
2. Build the zero-copy manifest (needs numpy and a ds4 V4.1 1017 GGUF for metadata cross-checks):
   `python3 gguf-tools/deepseek41_coder_manifest.py DIR /Users/celes/ai/models/ds4/DeepSeek-V4.1-Flash-1017-Q1.gguf DIR/ds4-coder-manifest.gguf`
   Verify: `python3 gguf-tools/tests_verify_coder_manifest.py DIR DIR/ds4-coder-manifest.gguf docs/data/coder_manifest.json`
3. Run: `./ds4 -m DIR/ds4-coder-manifest.gguf --nothink -p "..." -c 8192`
   The manifest maps backbone shards 2-5 in place (67.5 GiB resident) and reads the IQ4_NL Engram file by path. No SSD expert streaming.
4. Tests: `make test-engram`, `make test-deepseek41-gguf`, `make test-metal-coder-experts` (fixture: `tests/coder_expert_fixture.py`).

Do not run it while the production server is loaded: the two together exceed safe memory. Stop production with `launchctl bootout gui/501/com.celes.deepseek-v41-1017-server`; restore with `launchctl bootstrap gui/501 ~/Library/LaunchAgents/com.celes.deepseek-v41-1017-server.plist`.
