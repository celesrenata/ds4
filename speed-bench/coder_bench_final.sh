#!/bin/sh
# Final Coder benchmark: deployed-before (392b0be) vs deployed-now (291819a), Nix store builds.
# Fresh process per run, greedy, --nothink, builds alternated. Output: one JSON line per run.
# Usage: bench_final.sh OUT_JSONL PHASE   (PHASE = short | long)
OUT=$1; PHASE=$2
OLD=/nix/store/0gjjpxnkc5c2lxhi8bzj3gaxslxwx1qv-ds4-unstable-2026-11-28-gsq-rco-coder-392b0be
NEW=/nix/store/5afllcd0cr3ak2ggfsx5vagjc4z8mhhz-ds4-unstable-2026-11-28-gsq-rco-coder-291819a
M=/Users/celes/ai/models/deepseek-1017-coder/ds4-coder-manifest.gguf
D=/Users/celes/ai/models/ds4/DeepSeek-V4.1-Flash-1017-DSpark-MXFP4.gguf
W=/Users/celes/ai/ds4-coder-work
PROBE=/Users/celes/sources/celesrenata/ds4/.worktrees/gsq-rco-coder/tests/gsq_rco_context_probe.py
run() { # build mode prompt ctx ntok rep
  RB=$1; RM=$2; RP=$3; RC_=$4; RN=$5; RR=$6
  if [ "$RB" = old ]; then DIR=$OLD; else DIR=$NEW; fi
  EXTRA=""; [ "$RM" = dspark ] && EXTRA="--mtp-model $D --dspark"
  cd $DIR/share/ds4 || exit 1
  $DIR/bin/ds4 -m $M $EXTRA --nothink --prompt-file $RP --temp 0 -n $RN -c $RC_ > /tmp/bf.out 2> /tmp/bf.err
  RC=$?
  PF=$(grep -a -o 'prefill: [0-9.]*' /tmp/bf.err | tail -1 | awk '{print $2}')
  GN=$(grep -a -o 'generation: [0-9.]*' /tmp/bf.err | tail -1 | awk '{print $2}')
  NT=$(grep -a -o 'processing [0-9]* input' /tmp/bf.err | tail -1 | awk '{print $2}')
  SC=null
  case $RP in *ctx/p*) SC=$(python3 $PROBE score ${RP%.txt} /tmp/bf.out | python3 -c 'import json,sys; print(json.load(sys.stdin)["score"])') ;; esac
  echo "{\"build\":\"$RB\",\"mode\":\"$RM\",\"prompt\":\"$(basename $RP)\",\"prompt_tokens\":${NT:-null},\"ctx\":$RC_,\"gen_tokens\":$RN,\"rep\":$RR,\"rc\":$RC,\"prefill\":${PF:-null},\"decode\":${GN:-null},\"retrieval\":$SC}" >> $OUT
}
if [ "$PHASE" = short ]; then
  for R in 1 2 3; do
    for P in prompt2 prompt_edit prompt_json prompt_gen; do
      for MODE in plain dspark; do
        for B in old new; do run $B $MODE $W/$P.txt 8192 256 $R; done
      done
    done
  done
fi
if [ "$PHASE" = long ]; then
  for R in 1 2; do
    for B in old new; do run $B plain $W/ctx/p32000.txt 45056 128 $R; done
    for B in old new; do run $B dspark $W/ctx/p32000.txt 45056 128 $R; done
  done
  for B in old new; do run $B plain $W/ctx/p128000.txt 164096 120 1; done
fi
echo DONE >> $OUT.done
