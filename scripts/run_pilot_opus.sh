#!/usr/bin/env bash
# Opus 5.5 searches with the same seeds, budgets, worlds and auditor as the Haiku and Sonnet searches
# (run_pilot.sh and run_pilot_deu.sh). Opus needs Claude Code CLI 2.1.280 or newer; these runs used
# 2.1.352. The harness passes its own system prompt and turns tools off, so the CLI version does not
# change what the model sees.
# Usage: bash scripts/run_pilot_opus.sh <jkp data dir> <out dir>
set -u
D="$1"; OUT="$2"; BUDGET=40; A=claude-opus-5-5
run() { python -P scripts/run_search.py --data-dir "$D" --out "$OUT" --market "$1" --agent $A \
          --seed "$2" --budget $BUDGET --world "$3" --audit claude-sonnet-5-5 > /dev/null 2>> "$OUT/errors.log"; }
per_market() {
  m="$1"; n="$2"
  for s in $(seq 1 "$n"); do run "$m" "$s" real; done
  run "$m" 1 signflip
  echo "done $m $A" >> "$OUT/progress.log"
}
mkdir -p "$OUT"
per_market fra 2 &
per_market gbr 2 &
per_market deu 3 &
wait
echo "ALL DONE opus" >> "$OUT/progress.log"
