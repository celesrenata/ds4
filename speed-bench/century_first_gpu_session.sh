#!/bin/sh
# First GPU session checklist for Project Century. Run by hand once no other ds4 process is running.
# Stops at the first failure. Output goes to /tmp/century/first_session/.
set -e
cd "$(dirname "$0")/.."
if pgrep -f "bin/ds4|/ds4 |ds4-server" >/dev/null; then echo "another ds4 process is running; aborting"; exit 1; fi
pmset -g batt | head -1 | grep -q "AC Power" || { echo "not on AC power; aborting"; exit 1; }
O=/tmp/century/first_session; mkdir -p $O
W=/Users/celes/ai/ds4-coder-work; M=/Users/celes/ai/models/deepseek-1017-coder/ds4-coder-manifest.gguf
D=/Users/celes/ai/models/ds4/DeepSeek-V4.1-Flash-1017-DSpark-MXFP4.gguf
make -j18 ds4 tests/test_gpu_argmax_rows >/dev/null
echo "== 1. GPU argmax rows vs host"; ./tests/test_gpu_argmax_rows | tee $O/argmax.txt
run() { ./ds4 -m $M --mtp-model $D --dspark --nothink --prompt-file $W/prompt_edit.txt --temp 0 -n 256 -c 8192 "$@"; }
echo "== 2. output identity: legacy scan vs index (edit prompt)"
DS4_DSPARK_PLD_INDEX=0 run > $O/legacy.out 2> $O/legacy.err; run > $O/index.out 2> $O/index.err
cmp $O/legacy.out $O/index.out && echo "index output identical to legacy" || echo "DIFFERS (inspect: the index may pick a longer run)"
grep -a "generation:" $O/legacy.err $O/index.err
echo "== 3. GPU argmax on/off identity"
DS4_VERIFY_GPU_ARGMAX=1 run > $O/argmax_on.out 2> $O/argmax_on.err
cmp $O/index.out $O/argmax_on.out && echo "argmax output identical" || echo "ARGMAX DIFFERS: do not enable"
grep -a "generation:" $O/index.err $O/argmax_on.err
echo "== 4. width sweep (oracle drafts, verifier ceiling only)"
sh speed-bench/century_width_sweep.sh /tmp/century/w64 /tmp/century/ids/prompt_edit.txt $O/width.jsonl $W/prompt_edit.txt "1 2 4 8 12 16" 1
cat $O/width.jsonl
