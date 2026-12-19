# Pilot C: deviations from the pre-registration

Pre-registration file SHA-256: 45f355c4c26bd1d5db7d1da40e6d5bca9bd9a77ab3c5115a25c1f013f53a5411 (unchanged).

## 1. Code changed after registration and after the smoke test, before the full run (19 December 2026)

Reason: an independent correctness review of the code, run after the two smoke-test searches. No definition in sections 3 to 8 changed: worlds, seeds, searches, baselines, best trial, rules and outcomes are as registered. The changes make the run and the analysis do what those sections say.

- `scripts/run_pilot_c.sh`: the progress log recorded every job's exit code as 0 (the date call reset it); it now records the real code. On exit, the script stops its workers. It refuses to start if the pre-registration file is missing, if its hash is empty, or if it is not run from the repository root.
- `scripts/run_search.py` and `src/aba/ledger.py`: each search holds an operating-system lock on its folder while it runs (released by the OS even if the process is killed), so two processes can never append to one ledger. `world.json` and `summary.json` are written through a temporary file and a rename, so a crash cannot leave a half-written file.
- `src/aba/search.py`: on resume, a search whose last logged trials already meet the abort condition (more than 20% failed calls after at least 10 trials) is aborted, as an uninterrupted run would have been; a series file left by a first trial that was never logged is overwritten instead of blocking the resume.
- `src/aba/evaluate.py`: a trial set with one usable trial now has an effective count of 1 (sections 5 and 7: the top-five rule uses N = 1; the effective count is floored at 1). Before, it gave no decision.
- `scripts/pilot_c_analyse.py`: the cache of baseline results was removed (it was keyed by world seed only and could reuse stale results); baselines are recomputed on every run and are deterministic. Ledgers are verified before series files are read; a search that cannot be scored is reported by name instead of stopping the analysis; the baselines of a world are kept when its LLM search is excluded (section 5 defines them per world); searches without `summary.json` are listed as unfinished.

Checks after the changes: 152 tests pass. Three published Pilot B random searches rerun with the changed runner reproduce their ledgers (prompt hashes, strategies, statistics, series hashes) and summaries exactly. Re-analysing the two smoke-test searches gives the same LLM and random-search cells as before; only the top-five rule's effective-count cells changed from no decision to a decision.

Code SHA-256 after the changes:

    4fd4920c8f55f8506640525129336434708312d8399dc41d53fb742c5768dcb3  src/aba/agents.py
    740db848a1a5948085ff4b65beda0aefbf3750fe7d3576a381c2d0124d43550e  src/aba/auditor.py
    7b98860a36c35e9ee993f57289a5dc0c9e27d94fb8afe0b06f3cba7d48611bfe  src/aba/data.py
    0eb0a8de0e77ac78a168afd82b74f4c7e2321332639b0788660ff3f84ec2061c  src/aba/evaluate.py
    5fdc37d0f8c7a0d21f40fee5c12e03ffafa00c989f2740b2967ee980fff6684a  src/aba/ledger.py
    d20d8d329b5d640d6c107c10df5f3ccd5bcc38a7e3e3eb956509adb713251e17  src/aba/masking.py
    857bfefa01ca26252cc2fa3300d3c26e9338209e65616fe515068a3c5a23b054  src/aba/metrics.py
    f0079cabc85c5512c78209f88f6f7ae99cfc268f1c75900c2cfab635a6573a20  src/aba/search.py
    e597549087f3db60a0035c7396354ed635b5376106038e43223242ebaac51dec  src/aba/strategies.py
    aa83188b2f7bfac62cb0bbc9e145460a0c48bcc746f2f84dce007e282ad35e60  src/aba/worlds.py
    b9ae92b8ab74f35082ce110117483bf3928a3b0e30a22a59f00ebe5a59105c3d  scripts/run_search.py
    bfe9c5233dee4ca6c4a2e8c43fc4e5039ab4e1489beca8face1db4c738f441b7  scripts/run_pilot_c.sh
    c7e5ee20f24b1ba1d5bc294e58ab1b8bb2c31f1525018e5b8020ec8d9ae3f4f0  scripts/pilot_c_analyse.py

## 2. Readings of the pre-registration (not changes)

- Arm P, missing decision: when a rule gives no decision (for example the auditor call failed), the search is left out of that rule's denominator, as section 8 says ("missing for that rule only"), even if its best trial does not hold the planted factor.
- A ledger whose last line was cut off by a crash cannot be resumed; the search then has no `summary.json` and is listed as unfinished, not scored.

## Deviation: runner bug fixed after the first launch (19 Dec 2026, 01:12 Thai time)
- First launch (18:03 UTC) ran one search per worker (3 of 120: DEU Haiku, DEU Sonnet, FRA Haiku, sign-flip s1), then each worker stopped with `sr: unbound variable`. Cause: `run_job` assigned the array `sr` without `local`, overwriting the loop variable `sr` read by `while read`; under `set -u` the empty array then failed in the progress-log `echo`.
- Fix: `local sr=()` in `run_job`. No change to the design, worlds, seeds, models, rules or the pre-registration file (its SHA-256 is unchanged and checked by the runner).
- The 3 finished searches are kept; the relaunch skips them (idempotent runner).
- The interim tables written at 18:08 UTC cover those 3 searches only and are superseded by the final run.
- SHA-256 of `scripts/run_pilot_c.sh` after this fix: ef61ec65e0340843bbd55085bcd1863495e3ed0274719d4375931df7749dfade. All other files listed in section 1 are unchanged.

## Completion (19 Dec 2026)
- Relaunch 18:10:40 UTC, finished 20:46:50 UTC. 120 of 120 searches have `summary.json`; `errors.log` is empty; no search was excluded, unfinished or failed a check. 4,800 trials logged, 0 failed CLI calls, CLI-reported cost USD 103.55 including auditor calls (estimate in section 9 of the pre-registration: about USD 91).
- `tables.md` and `analysis.json` were produced by `scripts/pilot_c_analyse.py`; a second run of the same script reproduced them.

## Exploratory analysis (not pre-registered, added after the registered tables were read)
- `scripts/pilot_c_explore.py` writes `exploratory.md`. It asks why DSR+S rejects the agents' best trials even when they hold the planted edge, and whether a DSR that counts the 148 screen factors but takes its variance from the screen factors alone controls false admissions. It changes no registered result.
