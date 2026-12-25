# Running the ISTA GSQ-RCO Coder on ds4 (Metal)

Status: experimental. Correct text generation and reference parity demonstrated at short and ~3K context. Not production-ready (see docs/GSQ_RCO_JOURNEY.md, "Open").

Two GSQ-RCO checkpoints are supported:

| | 1017 Coder | 1214 GSQ-RCO |
|---|---|---|
| Repo | `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF` | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` |
| Routed experts | 192 (pruned) | 384 (full) |
| Layout | 6 shard names; shard 6 is a symlink to the Engram file | 5 shards; Engram and DSpark drafter are separate top-level files |
| Download target | `ds41f-gsq-rco-coder` | `ds41f-gsq-rco-coder-1214` |
| Reference GGUF revision | `1bae0e1088993b9b82de08f59de5be5a34e42170` | `8108c1f477ea07125394e8be834696f6f9b13cfe` |

The engine reads the expert count from the Coder GGUF metadata (`deepseek41.n_routed_experts`) and the server model id follows the checkpoint (`deepseek-v4.1-flash-1017-gsq-rco-coder` / `deepseek-v4.1-flash-1214-gsq-rco-coder`); KV-cache files are keyed by model id (7 = 192-expert, 8 = 384-expert).

1. Download (1017: about 183 GB; 1214: about 258 GB, pinned revisions):
   `./download_model.sh ds41f-gsq-rco-coder --dir /Users/celes/ai/models/deepseek-1017-coder`
   `./download_model.sh ds41f-gsq-rco-coder-1214 --dir /Users/celes/ai/models/deepseek-1214-coder`
2. Build the zero-copy manifest (needs numpy and a ds4 V4.1 GGUF of the matching checkpoint for metadata cross-checks):
   - 1017: `python3 gguf-tools/deepseek41_coder_manifest.py DIR /Users/celes/ai/models/ds4/DeepSeek-V4.1-Flash-1017-Q1.gguf DIR/ds4-coder-manifest.gguf`
   - 1214: `python3 gguf-tools/deepseek41_coder_manifest.py DIR REF1214.gguf DIR/ds4-coder-manifest.gguf --reference-revision 8108c1f477ea07125394e8be834696f6f9b13cfe`
     (REF1214 must be a ds4 V4.1 1214 GGUF at that revision; the tool reads only its header, but a full download is 365 GB.)
   Verify: `python3 gguf-tools/tests_verify_coder_manifest.py DIR DIR/ds4-coder-manifest.gguf docs/data/coder_manifest.json`
   Inventory (header-only, no numpy needed): `python3 gguf-tools/deepseek41_inspect_coder.py DIR -o inventory.json`
3. Run: `./ds4 -m DIR/ds4-coder-manifest.gguf --nothink -p "..." -c 8192`
   The manifest maps backbone shards in place (1017: 67.5 GiB resident; 1214: ~139 GiB) and reads the IQ4_NL Engram file by path. No SSD expert streaming.
4. Tests: `make test-engram`, `make test-deepseek41-gguf`, `make test-metal-coder-experts` (fixture: `tests/coder_expert_fixture.py`, expert-count general).

Do not run either while the production server is loaded: the two together exceed safe memory. Stop production with `launchctl bootout gui/501/com.celes.deepseek-v41-1017-server`; restore with `launchctl bootstrap gui/501 ~/Library/LaunchAgents/com.celes.deepseek-v41-1017-server.plist`.
