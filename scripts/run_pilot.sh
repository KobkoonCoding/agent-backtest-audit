#!/usr/bin/env bash
# Pilot batch: LLM-agent searches (masked FR/UK; design-period results only), sign-flip null worlds,
# Sonnet auditor. Opus 5.5 was listed but CLI 2.1.247 does not support it; see run_pilot_opus.sh.
# Usage: bash scripts/run_pilot.sh <jkp data dir> <out dir>
set -u
D="$1"; OUT="$2"; BUDGET=40
run() { python -P scripts/run_search.py --data-dir "$D" --out "$OUT" --market "$1" --agent "$2" \
          --seed "$3" --budget $BUDGET --world "$4" --audit claude-sonnet-5-5 > /dev/null 2>> "$OUT/errors.log"; }
per_agent() {
  a="$1"
  for m in fra gbr; do for s in 1 2; do run $m $a $s real; done; run $m $a 1 signflip; done
  echo "done $a" >> "$OUT/progress.log"
}
mkdir -p "$OUT"
per_agent claude-haiku-5-5 &
per_agent claude-sonnet-5-5 &
per_agent claude-opus-5-5 &
wait
echo "ALL DONE" >> "$OUT/progress.log"
