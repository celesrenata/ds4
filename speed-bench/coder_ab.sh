#!/bin/sh
# Alternating A/B decode/prefill benchmark for the GSQ-RCO Coder.
# Usage: coder_ab.sh PAIRS PROMPT_FILE "ENV_A" "ENV_B" [extra ds4 args]
# ENV_* are space-separated VAR=value lists ("" for none). Prints medians.
P=$1; PROMPT=$2; A=$3; B=$4; shift 4
M=${CODER_MANIFEST:-/Users/celes/ai/models/deepseek-1017-coder/ds4-coder-manifest.gguf}
T=$(mktemp -d)
for i in $(seq 1 $P); do
  for side in A B; do
    if [ $side = A ]; then E=$A; else E=$B; fi
    env $E ./ds4 -m "$M" --nothink --prompt-file "$PROMPT" --temp 0 -n 256 -c 8192 "$@" > /dev/null 2> $T/err
    grep -o 'prefill: [0-9.]* t/s, generation: [0-9.]*' $T/err | awk -v s=$side '{print s, $2, $5}' >> $T/res
  done
done
for side in A B; do
  grep "^$side " $T/res | awk '{print $2}' | sort -n | awk -v s=$side '{a[NR]=$1} END {printf "%s prefill median %.1f", s, a[int((NR+1)/2)]}'
  grep "^$side " $T/res | awk '{print $3}' | sort -n | awk '{a[NR]=$1} END {printf "  decode median %.2f (n=%d)\n", a[int((NR+1)/2)], NR}'
done
rm -rf $T
