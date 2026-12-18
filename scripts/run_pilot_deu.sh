#!/usr/bin/env bash
# German real-world LLM searches (Germany's validation and holdout were already used in the first
# pilot, so they are the only out-of-sample periods the pilot opens) plus German sign-flip worlds.
# Usage: bash scripts/run_pilot_deu.sh <jkp data dir> <out dir>
set -u
D="$1"; OUT="$2"; BUDGET=40
run() { python -P scripts/run_search.py --data-dir "$D" --out "$OUT" --market deu --agent "$1" \
          --seed "$2" --budget $BUDGET --world "$3" --audit claude-sonnet-5-5 > /dev/null 2>> "$OUT/errors.log"; }
per_agent() {
  a="$1"
  for s in 1 2 3; do run $a $s real; done
  run $a 1 signflip
  echo "done deu $a" >> "$OUT/progress.log"
}
mkdir -p "$OUT"
per_agent claude-haiku-5-5 &
per_agent claude-sonnet-5-5 &
wait
echo "ALL DONE deu" >> "$OUT/progress.log"
