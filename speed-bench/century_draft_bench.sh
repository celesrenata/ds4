#!/bin/sh
# Project Century DSpark benchmark: deployed build vs Century wide-verify build, every DSpark row of the
# README table. Fresh process per run, builds alternated, greedy, --nothink. One JSON line per run.
# Usage: century_draft_bench.sh OUT_JSONL [phases: short long 1m]
OUT=$1; shift; PHASES=${*:-short long 1m}
OLD=${OLD_BUILD:-/nix/store/5afllcd0cr3ak2ggfsx5vagjc4z8mhhz-ds4-unstable-2026-11-28-gsq-rco-coder-291819a}
NEW_DIR=${NEW_DIR:-/tmp/century/w64}          # ds4 built with -DDS4_VERIFY_WIDTH=64, metal/ beside it
NEW_COMMIT=${NEW_COMMIT:-e55f7af}
M=/Users/celes/ai/models/deepseek-1017-coder/ds4-coder-manifest.gguf
D=/Users/celes/ai/models/ds4/DeepSeek-V4.1-Flash-1017-DSpark-MXFP4.gguf
W=/Users/celes/ai/ds4-coder-work
PROBE=$(cd "$(dirname "$0")/.." && pwd)/tests/gsq_rco_context_probe.py
run() { # build prompt ctx ntok rep
  if [ "$1" = old ]; then DIR=$OLD/share/ds4; BIN=$OLD/bin/ds4; ENG=291819a; else DIR=$NEW_DIR; BIN=$NEW_DIR/ds4; ENG=$NEW_COMMIT-w64; fi
  PWR=$(pmset -g batt | head -1 | grep -q "AC Power" && echo AC || echo BATTERY)
  ( cd $DIR && /usr/bin/time -l $BIN -m $M --mtp-model $D --dspark --nothink --prompt-file $2 --temp 0 -n $4 -c $3 > /tmp/cdb.out 2> /tmp/cdb.err )
  RC=$?
  PF=$(grep -a -o 'prefill: [0-9.]*' /tmp/cdb.err | tail -1 | awk '{print $2}')
  GN=$(grep -a -o 'generation: [0-9.]*' /tmp/cdb.err | tail -1 | awk '{print $2}')
  NT=$(grep -a -o 'processing [0-9]* input' /tmp/cdb.err | tail -1 | awk '{print $2}')
  RSS=$(grep -a "maximum resident" /tmp/cdb.err | awk '{print $1}')
  SC=null
  case $2 in *ctx/p*) SC=$(python3 $PROBE score ${2%.txt} /tmp/cdb.out | python3 -c 'import json,sys; print(json.load(sys.stdin)["score"])') ;; esac
  H=$(md5 -q /tmp/cdb.out | cut -c1-8)
  echo "{\"build\":\"$1\",\"engine\":\"$ENG\",\"prompt\":\"$(basename $2)\",\"prompt_tokens\":${NT:-null},\"ctx\":$3,\"gen_tokens\":$4,\"rep\":$5,\"rc\":$RC,\"prefill\":${PF:-null},\"decode\":${GN:-null},\"retrieval\":$SC,\"peak_rss\":${RSS:-null},\"output_md5\":\"$H\",\"power\":\"$PWR\"}" >> $OUT
}
for PH in $PHASES; do
  case $PH in
  short) for R in 1 2 3; do for P in prompt2 prompt_edit prompt_json prompt_gen; do
           for B in old new; do run $B $W/$P.txt 8192 256 $R; done; done; done ;;
  long)  for R in 1 2; do for B in old new; do run $B $W/ctx/p32000.txt 45056 128 $R; done; done
         for B in old new; do run $B $W/ctx/p128000.txt 164096 120 1; done ;;
  1m)    for B in new old; do run $B $W/ctx/p1195000.txt 1048576 120 1; done ;;
  esac
done
echo DONE >> $OUT.done
