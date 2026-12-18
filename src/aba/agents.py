"""Proposer backends: LLM agents (Claude CLI, Ollama) and non-LLM baselines.

Every backend returns (raw_response_text, proposal_dict_or_None, meta).
The harness, not the agent, runs backtests and keeps the ledger.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .strategies import MAX_FACTORS, TIMINGS, WEIGHTINGS

SYSTEM = ("You are a quantitative researcher at an asset manager. You design factor-allocation "
          "strategies. Reply with one JSON object only, no prose outside the JSON.")


def claude_executable() -> str:
    """Locate the Claude Code binary (the npm .cmd shim cannot take long multi-line args)."""
    env = os.environ.get("CLAUDE_BIN")
    if env:
        return env
    shim = shutil.which("claude")
    if shim:
        exe = Path(shim).parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
        return str(exe) if exe.exists() else shim
    raise FileNotFoundError("Claude Code CLI not found; set CLAUDE_BIN")


def extract_json(text: str) -> dict | None:
    """Return the first JSON object found in text, or None."""
    for match in re.finditer(r"\{.*?\}", text, flags=re.S):
        snippet = match.group(0)
        depth_ok = snippet.count("{") == snippet.count("}")
        if not depth_ok:
            continue
        try:
            obj = json.loads(snippet)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        obj = json.loads(text[start:end])
        return obj if isinstance(obj, dict) else None
    except (ValueError, json.JSONDecodeError):
        return None


@dataclass
class ClaudeCLI:
    """Claude via the local Claude Code CLI in minimal headless mode (no tools, no MCP)."""
    model: str = "claude-haiku-5-5"
    effort: str = "low"
    timeout_s: int = 300
    system: str = SYSTEM
    name: str = field(init=False)

    def __post_init__(self):
        self.name = self.model

    def propose(self, prompt: str) -> tuple[str, dict | None, dict]:
        cmd = [claude_executable(), "-p", "--model", self.model, "--effort", self.effort,
               "--output-format", "json",
               "--system-prompt", self.system, "--tools", "", "--strict-mcp-config",
               "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands",
               "--setting-sources", "", "--no-session-persistence"]
        try:
            out = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                                 encoding="utf-8", timeout=self.timeout_s, check=False)
            payload = json.loads(out.stdout)
            text = str(payload.get("result", ""))
            if payload.get("is_error") or text.startswith("API Error"):
                return text, None, {"error": text[:300] or "is_error"}
            meta = {"model_reported": list((payload.get("modelUsage") or {}).keys()),
                    "effort": self.effort,
                    "cost_usd": payload.get("total_cost_usd"),
                    "usage": payload.get("usage", {}).get("input_tokens"),
                    "output_tokens": payload.get("usage", {}).get("output_tokens")}
        except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as exc:
            return f"ERROR: {exc}", None, {"error": str(exc)}
        return text, extract_json(text), meta


@dataclass
class Ollama:
    """Open-weight model served by a local Ollama instance."""
    model: str = "scb10x/typhoon2.5-qwen3-4b:latest"
    url: str = "http://localhost:11434/api/chat"
    temperature: float = 0.7
    seed: int = 0
    timeout_s: int = 600
    name: str = field(init=False)

    def __post_init__(self):
        self.name = f"ollama-{self.model.split('/')[-1].split(':')[0]}"

    def propose(self, prompt: str) -> tuple[str, dict | None, dict]:
        body = {"model": self.model, "stream": False, "format": "json",
                "options": {"temperature": self.temperature, "seed": self.seed},
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": prompt}]}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return f"ERROR: {exc}", None, {"error": str(exc)}
        text = payload.get("message", {}).get("content", "")
        meta = {"model_reported": [payload.get("model")], "temperature": self.temperature,
                "seed": self.seed, "eval_count": payload.get("eval_count")}
        return text, extract_json(text), meta


@dataclass
class RandomSearch:
    """Random draws from the strategy grammar.

    Signs are +1 with probability 0.8: JKP factors are oriented by their published sign,
    so the baseline is an informed random search, not a pure null draw.
    """
    ids: list[str]
    seed: int = 0
    name: str = "random"

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed + 1_000_000)

    def propose(self, prompt: str) -> tuple[str, dict | None, dict]:
        k = int(self.rng.integers(1, MAX_FACTORS + 1))
        factors = list(self.rng.choice(self.ids, size=k, replace=False))
        prop = {"factors": factors,
                "signs": [int(s) for s in self.rng.choice([-1, 1], size=k, p=[0.2, 0.8])],
                "weighting": str(self.rng.choice(WEIGHTINGS)),
                "timing": str(self.rng.choice(TIMINGS))}
        return json.dumps(prop), prop, {}
