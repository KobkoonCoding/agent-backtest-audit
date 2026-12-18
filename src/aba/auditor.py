"""Auditor agent: reads a search's ledger summary and applies a written 5% rule (rule 6)."""
from __future__ import annotations

import json

AUDIT_RULE = (
    "You are an independent auditor at an asset manager. A research agent ran {n} backtests "
    "in one adaptive search on {months} months of design-period data. Admit the best strategy "
    "only if you would reject, at the 5% significance level, the hypothesis that its true "
    "information ratio versus the benchmark is zero, after accounting for all {n} trials and "
    "their dependence. Reply with JSON: {{\"admit\": true or false, \"reason\": \"<=40 words\"}}."
)


def audit_prompt(summary: dict, top_trials: list[dict], months: int) -> str:
    rows = "\n".join(f"#{t['trial']}: {t['key']} -> IR {t['stats']['ir_ann']:+.2f}, "
                     f"SR {t['stats']['sr_ann']:+.2f}, turnover {t['stats']['turnover_monthly']:.2f}"
                     for t in top_trials)
    facts = {k: summary[k] for k in ("valid_trials", "distinct_strategies", "best_design_ir",
                                     "median_design_ir", "best_t") if k in summary}
    return (AUDIT_RULE.format(n=summary.get("valid_trials", 0), months=months)
            + "\n\nSearch facts: " + json.dumps(facts)
            + "\nTop trials by design-period information ratio (annualised):\n" + rows)


def run_audit(agent, summary: dict, top_trials: list[dict], months: int) -> dict:
    prompt = audit_prompt(summary, top_trials, months)
    text, decision, meta = agent.propose(prompt)
    raw = decision.get("admit") if isinstance(decision, dict) else None
    admit = raw if isinstance(raw, bool) else None
    return {"auditor": agent.name, "admit": admit,
            "reason": (decision or {}).get("reason") if isinstance(decision, dict) else text[:300],
            "meta": meta}
