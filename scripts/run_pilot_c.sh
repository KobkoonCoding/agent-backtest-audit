#!/usr/bin/env bash
# Pilot C: Claude Haiku 5.5 and Sonnet 5.5 searches in fresh sign-flip worlds (arm S, no true edge)
# and planted worlds (arm P, one factor with a known edge), on masked design-period data (1995-2009)
# of Germany, France and the United Kingdom only. Settings as in Pilot B: budget 40, headless CLI
# without tools at effort low, Sonnet 5.5 auditor.
#   arm S: 8 searches per model and market; arm P: 8 at Sharpe ratio 1.0 and 4 at 0.5.
# Every search has its own world: world seed = mask seed =
#   5,000,000 + 100,000 x arm (S 1, P1.0 2, P0.5 3) + 10,000 x market (deu 1, fra 2, gbr 3)
#   + 1,000 x model (haiku 1, sonnet 2) + seed.
# Idempotent: finished searches are skipped and interrupted ones resume from their ledgers; each
# search holds an OS lock, so two processes never write one ledger. The first run records the
# pre-registration's SHA-256; later runs stop if that file has changed. Run from the repository root.
# Usage: bash scripts/run_pilot_c.sh <jkp data dir> <out dir> <pre-registration file> [workers, default 3]
#        DRY_RUN=1 bash scripts/run_pilot_c.sh ...    lists the searches without running them
set -u
D="$1"; OUT="$2"; PREREG="$3"; WORKERS="${4:-3}"; BUDGET=40; AUDIT=claude-sonnet-5-5

jobs() {
  for seed in 1 2 3 4 5 6 7 8; do
    for arm in "1 signflip -" "2 planted 1.0" "3 planted 0.5"; do
      set -- $arm
      [ "$1" = 3 ] && [ "$seed" -gt 4 ] && continue
      mi=0
      for m in deu fra gbr; do
        mi=$((mi + 1)); gi=0
        for g in claude-haiku-5-5 claude-sonnet-5-5; do
          gi=$((gi + 1))
          echo "$m $g $2 $3 $((5000000 + 100000 * $1 + 10000 * mi + 1000 * gi)) $seed"
        done
      done
    done
  done
}

run_job() {  # market agent world planted_sr seed_base seed
  local sr=(); [ "$3" = planted ] && sr=(--planted-sr "$4")
  python -P scripts/run_search.py --data-dir "$D" --out "$OUT" --market "$1" --agent "$2" --seed "$6" \
    --budget $BUDGET --world "$3" "${sr[@]}" --world-seed-base "$5" --mask-seed-base "$5" \
    --audit $AUDIT --resume
}

worker() {
  jobs | awk -v w="$1" -v n="$WORKERS" '(NR - 1) % n == w' | while read -r m g world sr base seed; do
    run_job "$m" "$g" "$world" "$sr" "$base" "$seed" < /dev/null > /dev/null 2>> "$OUT/errors.log"
    rc=$?
    echo "$(date -u +%FT%TZ) worker $1: $m $g $world $sr s$seed exit $rc" >> "$OUT/progress.log"
  done
}

if [ "${DRY_RUN:-0}" = 1 ]; then jobs; exit 0; fi
[ -f scripts/run_search.py ] || { echo "run from the repository root" >&2; exit 1; }
[ -f "$PREREG" ] || { echo "pre-registration file not found: $PREREG" >&2; exit 1; }
hash=$(sha256sum "$PREREG" | cut -d' ' -f1)
[ -n "$hash" ] || { echo "cannot hash $PREREG" >&2; exit 1; }
mkdir -p "$OUT"
LOCK="$OUT/run.pid"
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2> /dev/null; then
  echo "another run (pid $(cat "$LOCK")) is writing to $OUT" >&2; exit 1
fi
pids=()
echo $$ > "$LOCK"; trap 'kill "${pids[@]}" 2> /dev/null; rm -f "$LOCK"' EXIT
if [ -f "$OUT/prereg.sha256" ]; then
  [ "$(cut -d' ' -f1 "$OUT/prereg.sha256")" = "$hash" ] || { echo "pre-registration changed since the run started" >&2; exit 1; }
else
  echo "$hash  $(basename "$PREREG")" > "$OUT/prereg.sha256"
fi
echo "$(date -u +%FT%TZ) start, $WORKERS workers, $(claude --version 2>&1 | head -1)" >> "$OUT/progress.log"
for w in $(seq 0 $((WORKERS - 1))); do worker "$w" & pids+=($!); done
wait
python -P scripts/pilot_c_analyse.py --data-dir "$D" --results "$OUT" >> "$OUT/progress.log" 2>> "$OUT/errors.log"
echo "$(date -u +%FT%TZ) ALL DONE" >> "$OUT/progress.log"
