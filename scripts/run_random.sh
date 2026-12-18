#!/usr/bin/env bash
# Random-search baseline with the same grammar and budget (no LLM, no cost).
# Out-of-sample periods are scored only for markets in aba.data.PILOT_OOS_MARKETS (Germany).
# One process per market and world; each loads the data once and loops over seeds.
# Usage: bash scripts/run_random.sh <jkp data dir> <out dir> <n seeds>
set -u
D="$1"; OUT="$2"; N="$3"
mkdir -p "$OUT"
for w in real signflip; do for m in deu fra gbr; do
  python -P scripts/run_search.py --data-dir "$D" --out "$OUT" --market $m --agent random --seed "1-$N" \
    --budget 40 --world $w > /dev/null 2>> "$OUT/errors.log" &
done; done
wait
echo "ALL DONE" >> "$OUT/progress.log"
