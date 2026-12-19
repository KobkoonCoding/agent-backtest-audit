# agent-backtest-audit

Search-aware evaluation of strategies found by AI research agents, on European factor data.

An AI agent can propose and backtest many strategies in one search. Each backtest is a trial.
If trials are not counted, the best backtest overstates expected performance. This repository
contains a small, auditable harness that:

- lets an LLM agent (or a non-LLM baseline) search a fixed strategy grammar over **masked**
  factor returns (factor names and calendar dates hidden);
- writes every trial to an **append-only, hash-chained ledger** (prompt hash, full response,
  model, strategy, design-period statistics, return-series hash);
- evaluates each search with **multiple-testing rules** (deflated Sharpe ratio with nominal and
  effective trial counts, the t > 3 hurdle) and an **auditor agent** that applies a written 5% rule;
- measures out-of-sample results on **later years** (and optionally other European markets),
  and reports the out-of-sample drop of the best trial (a matched reference that separates selection
  loss from premium decay is planned);
- runs the same searches in **sign-flip null worlds** (no true edge) to measure false admissions.

It is research code. It is not investment advice.

## Data

JKP Global Factor Data, country-level monthly long-short factor returns, capped value-weighted
(https://jkpfactors.com/). Licence: CC BY-NC 4.0. Cite Jensen, Kelly and Pedersen (2023),
"Is there a replication crisis in finance?", *Journal of Finance* 78(5), 2465-2518.
This repository does **not** redistribute the data or derived return series.

```bash
python -P scripts/download_jkp.py data/jkp      # 17 European markets, about 16 MB
```

## Closed periods

The pilot opens validation (2010-2014) and holdout (2015-2025) results only for markets listed in
`aba.data.PILOT_OOS_MARKETS` (Germany, whose later periods were already used in an earlier pilot).
For every other market it reports design-period and null-world results only, so their later
periods stay closed for the main study. Change this list only in a pre-registered study.

## Layout

| Path | Content |
|---|---|
| `src/aba/data.py` | load JKP panels, sample splits (design 1995-2009, validation 2010-2014, holdout 2015-2025) |
| `src/aba/masking.py` | hide factor names (F001...) and dates (t = 1..T) |
| `src/aba/strategies.py` | strategy grammar, backtest without look-ahead, between-factor turnover |
| `src/aba/ledger.py` | append-only hash-chained JSONL ledger and `verify()` |
| `src/aba/agents.py` | Claude Code CLI agent (minimal headless mode), Ollama agent, random search |
| `src/aba/search.py` | one adaptive search: fixed-length history prompt, harness-run backtests |
| `src/aba/evaluate.py` | trial counts, admission rules (DSR with four choices of the variance term, with and without the factor screen), holdout and country-holdout results |
| `src/aba/auditor.py` | auditor agent (rule 6) |
| `src/aba/worlds.py` | sign-flip null worlds and planted worlds (one factor with a known Sharpe ratio) |
| `scripts/run_search.py` | one search: agent, market, world, seed, budget, optional auditor |
| `scripts/run_pilot.sh`, `run_pilot_deu.sh`, `run_random.sh` | pilot batches |
| `scripts/reevaluate.py`, `aggregate.py` | re-score ledgers with current code; pilot tables |
| `scripts/robustness_dsr.py`, `robustness_extras.py` | Pilot B admissions under other DSR variance terms; disclosure line, cross-market correlation, publication years |
| `scripts/run_pilot_c.sh`, `pilot_c_analyse.py`, `pilot_c_runtime.py`, `pilot_c_explore.py` | Pilot C: agent searches in fresh sign-flip and planted worlds (design period only), their tables, run-time estimate, exploratory analysis |
| `scripts/probe_reidentify.py` | can a model name a masked factor or date the series? |
| `scripts/download_jkp.py` | download the 17 European JKP files (not redistributed) |
| `tests/` | no-look-ahead, ledger integrity, masking, grammar validation, DSR checks |

## Reproduce

```bash
pip install -r requirements.txt
python -P -m pytest -q tests
python -P scripts/run_search.py --data-dir data/jkp --out results/demo --market fra \
    --agent random --seed 1 --budget 40 --world real
```

LLM agents need the Claude Code CLI (`claude`) or a local Ollama server.

## Pilot results (18 December 2026)

`results/pilot-tables.md` holds the tables, generated from the search summaries by
`scripts/tables.py`; `results/pilot-figure.pdf` the figure. 30 searches of 40 trials by Claude
Haiku 5.5, Sonnet 5.5 and Opus 5.5 (masked France, United Kingdom and Germany; 9 in sign-flip
worlds) and 600 random searches. Re-create them with:

```bash
bash scripts/run_random.sh data/jkp results/baseline-random-2026-12 100
bash scripts/run_pilot.sh data/jkp results/pilot-llm-2026-12        # needs the claude CLI
bash scripts/run_pilot_deu.sh data/jkp results/pilot-llm-2026-12
bash scripts/run_pilot_opus.sh data/jkp results/pilot-llm-2026-12   # Claude Code 2.1.280 or newer
python -P scripts/reevaluate.py --data-dir data/jkp results/pilot-llm-2026-12 results/baseline-random-2026-12
python -P scripts/tables.py results/pilot-llm-2026-12 results/baseline-random-2026-12 results/pilot-tables.md
```

LLM outputs vary between runs, so a re-run gives new ledgers; the published ledgers are the record.

## Pilot C (pre-specified analysis plan, 19 December 2026)

120 searches of 40 trials by Claude Haiku 5.5 and Sonnet 5.5 on the 1995-2009 design data of
Germany, France and the United Kingdom, each in its own new world: 48 sign-flip worlds (no edge) and
72 planted worlds (one factor with an expected annualised Sharpe ratio of 1.0 or 0.5). Random search
(20 per world) and the top-five rule run in the same worlds. The analysis plan was written and hashed
before the first model call; it was not filed with a public registry. `results/pilot-c-2026-12/`
holds its SHA-256 (`prereg.sha256`), the deviations, `tables.md` (the planned tables, Wilson 95%
intervals) and `exploratory.md` (not in the plan). The plan itself is available from the author on
request.

- No edge: the DSR on the proposed trials admitted a false best trial in 22 to 47 of 48 agent
  searches across the planned variance and count choices (44 with the published variance term and
  the nominal count); random search, 0 to 22 of 960. The top-five rule, scored as one trial: 45 of 48.
- Planted edge at 1.0: the agents' best trial held it in 48 of 48 searches (random search: 224 of
  960). The DSR that adds the 148 factor statistics with the nominal count admitted no false best
  trial, but none of these 48 edges either; with the effective count it admitted 27 false best trials
  and 37 edges. In the agents' searches, no rule tested did both.
- Exploratory: pooling the agents' trials, mostly near the top, with the factors inflates the DSR's
  variance term; with the factors' own variance it admits 25 of 48 false best trials.

```bash
bash scripts/run_pilot_c.sh data/jkp_eu results/pilot-c-2026-12 <analysis plan file> 3
python -P scripts/pilot_c_analyse.py --data-dir data/jkp_eu --results results/pilot-c-2026-12
python -P scripts/pilot_c_explore.py --data-dir data/jkp_eu --results results/pilot-c-2026-12
```

## Two related studies

Both use only data the pilot has already opened: Germany 1995-2025, and France and the United
Kingdom 1995-2009. Neither runs a strategy search.

**Masking (`src/aba/reid.py`, `src/aba/famafrench.py`, `scripts/p2_*.py`,
`results/p2-masking-2026-12/`).** Can a masked panel of monthly factor returns be located in time
and identity? Three attacks: the model guesses from a masked window; the model writes down public
Fama-French series from memory and a script matches them to the window; public data from the other
markets are matched without an LLM. It also measures what stronger masks cost, and how closely the
recalled series match the published ones. The Fama-French files come from the Kenneth R. French
Data Library and are not redistributed.

```bash
python -P scripts/p2_items.py --data-dir data/jkp --out results/p2-masking-2026-12
python -P scripts/p2_run_llm.py --data-dir data/jkp --out results/p2-masking-2026-12 --experiment e1   # also e2, e4, e1_high
python -P scripts/p2_analyze.py --data-dir data/jkp --out results/p2-masking-2026-12
python -P scripts/p2_recall.py --ff-dir <fama-french dir> --data-dir data/jkp --out results/p2-masking-2026-12 --downloaded 2026-12-18
python -P scripts/p2_tables.py --out results/p2-masking-2026-12
```

**Factor names (`src/aba/names.py`, `scripts/p3_*.py`, `results/p3-names-2026-12/`).** Shown only a
factor's name and definition, how well do models rank European factor premia, and do they recall
annual factor returns? Factor metadata (reference, year, sign) are read from the JKP documentation
(https://data.jkpfactors.com/documents/Documentation.pdf), which you download yourself.

```bash
python -P scripts/p3_factor_meta.py --pdf Documentation.pdf --data-dir data/jkp --out results/p3-names-2026-12
python -P scripts/p3_run.py --out results/p3-names-2026-12 --experiment e1    # also e3
python -P scripts/p3_analyse_v2.py --data-dir data/jkp --out results/p3-names-2026-12
```

## Use it on your own data

The test worlds work on any panel of monthly returns (rows are months, columns are strategies or
signals). Run your own search or selection rule in many such worlds. The share of no-edge worlds in
which it admits something is its false-admission rate; the share of planted worlds in which it admits
the planted column is its power.

```python
import sys; sys.path.insert(0, "src")
import pandas as pd
from aba.worlds import sign_flip, plant

panel = pd.read_csv("my_returns.csv", index_col=0, parse_dates=True)  # T x N monthly returns
null_world = sign_flip(panel, seed=1)              # no true edge; keeps volatility and co-movement
planted = plant(null_world, seed=1, target_sr=1.0) # one column gets annualised Sharpe ratio 1.0
print(planted.factor, planted.drift)
```

Each line of a ledger is one trial. The first line of the pilot search `deu_claude-sonnet-5-5_real_s1`,
abridged:

```json
{"search_id": "deu_claude-sonnet-5-5_real_s1", "trial": 1, "agent": "claude-sonnet-5-5",
 "world": "real", "prompt_sha256": "7220f69c...", "response": "{\"factors\": [\"F002\", ...]}",
 "key": "+F002,+F102,+F120,+F123,+F146|inverse_vol|none",
 "stats": {"ir_ann": 1.293, "sr_ann": 1.598, "months": 168, "...": "..."},
 "series_sha256": "3fa02e8b9bbe...", "prev_hash": "000000000000...", "hash": "bcfc1b3859cb..."}
```

A one-line trial disclosure for an investment committee, filled from the same search (pilot
illustration; the haircut is not yet calibrated): Claude Sonnet 5.5, Germany, masked; 40 trials
proposed, 6 distinct, 1.1 effective; 148 factor statistics seen; 168 design months; IR 1.67
(t = 6.24); DSR on proposed trials: admit; DSR counting the 148 seen (nominal count): reject; auditor: admit;
Germany 2015-2025 IR 0.42, as for holding the table's top five factors (Germany's later years
were already used in an earlier pilot, so this is not out-of-sample evidence).

## Files not in this repository

- JKP data and every derived return series (`data/`, `results/**/series/`).
- Files that embed masked JKP return windows: the items and call log of the masking study and the
  re-identification probe. They are available from the author on request.
- Files that quote the JKP documentation: the factor metadata, prompts and call log of the
  factor-names study. Rebuild them with `scripts/p3_factor_meta.py`.

Every published ledger keeps its hash chain, so any change to a published line is detectable.

## Limitations of the pilot

- One model family (Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5). Opus needs Claude Code 2.1.280 or
  newer, so its searches ran with 2.1.352 (`scripts/run_pilot_opus.sh`); a first attempt with 2.1.247
  returned no valid trial and its ledgers are kept in `results/failed-opus-cli-2.1.247/`. A small
  open-weight model (4B parameters) did not follow the grammar in test calls. The auditor is from the
  same family and sees only a summary.
- The agent picks from the grammar and calls no tools; the factor table it sees is not counted
  as trials (see `screen_admission` in `src/aba/evaluate.py` for a diagnostic that counts it).
- Out-of-sample results only for Germany, whose later periods were already used.
- 40 trials per search, three design markets, a small number of seeds.
- Returns are gross of trading costs inside each factor; only between-factor turnover is measured.
- Agents are instructed to use only the information in the prompt; the harness cannot prove
  that a model did not recall facts from pre-training (see the re-identification probe).

## Licence

Code: MIT (see `LICENSE`). Data: see above.
