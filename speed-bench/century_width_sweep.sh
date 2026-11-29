#!/bin/sh
# Project Century verifier-width sweep with ORACLE drafts (verifier ceiling, not production throughput).
# Usage: century_width_sweep.sh BIN_DIR IDS_FILE OUT_JSONL PROMPT_FILE "WIDTHS" [reps]
#   BIN_DIR must hold a ds4 built with -DDS4_VERIFY_WIDTH>=max width and the metal/ dir.
#   IDS_FILE: line 1 prompt ids, line 2 greedy ids (see tests/pld_replay.c).
# One fresh process per run. Records decode t/s, mean verify ms per cycle, accepted per cycle, peak RSS.
BIN=$1; IDS=$2; OUT=$3; PROMPT=$4; WIDTHS=$5; REPS=${6:-3}
M=${CODER_MANIFEST:-/Users/celes/ai/models/deepseek-1017-coder/ds4-coder-manifest.gguf}
D=${DSPARK_MODEL:-/Users/celes/ai/models/ds4/DeepSeek-V4.1-Flash-1017-DSpark-MXFP4.gguf}
N=${GEN_TOKENS:-320}
BATT=$(pmset -g batt | head -1 | sed "s/Now drawing from //")
COMMIT=$(git -C "$BIN" rev-parse --short HEAD 2>/dev/null || echo unknown)
T=$(mktemp -d)
for r in $(seq 1 $REPS); do
  for W in $WIDTHS; do
    if [ "$W" = 1 ]; then EXTRA=""; ENVV="X=1"; else
      EXTRA="--mtp-model $D --dspark"
      ENVV="DS4_CENTURY_ORACLE=$IDS DS4_CENTURY_ORACLE_W=$((W-1)) DS4_DSPARK_PLD_MAX=$((W-1)) DS4_DSPARK_SPEC_LOG=1 DS4_DSPARK_SCHEDULER=0"
    fi
    ( cd "$BIN" && env $ENVV /usr/bin/time -l ./ds4 -m $M $EXTRA --nothink --prompt-file $PROMPT --temp 0 -n $N -c 8192 > $T/out 2> $T/err )
    DEC=$(grep -a -o 'generation: [0-9.]*' $T/err | tail -1 | awk '{print $2}')
    RSS=$(grep -a "maximum resident" $T/err | awk '{print $1}')
    # generated text shares stderr, so match the log record itself rather than field positions
    STAT=$(grep -a -o "proposed=[0-9]* accepted=[0-9]* draft=[0-9.]* ms verify=[0-9.]*" $T/err | tr '=' ' ' | awk -v w=$((W-1)) '
      { c++; if ($2==w) { n++; acc+=$4; vs+=$9 } }
      END { printf "%d %d %.2f %.3f", c, n, (n?acc/n:0), (n?vs/n:0) }')
    set -- $STAT
    echo "{\"width\":$W,\"rep\":$r,\"decode\":${DEC:-null},\"cycles\":${1:-0},\"full_width_cycles\":${2:-0},\"mean_accepted\":${3:-0},\"mean_verify_ms\":${4:-0},\"peak_rss_bytes\":${RSS:-null},\"power\":\"$BATT\",\"engine\":\"$COMMIT\"}" >> $OUT
  done
done
rm -rf $T
