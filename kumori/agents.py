"""Running the agents and reading what they wrote.

mode = "command": one process per brief, started from the command template in the spec sheet
                  ({brief}, {model} and {reasoning} are filled in). Each agent writes agent_<j>.json
                  into the round folder. If too few deliver, wait and retry the same round.
mode = "mock":    a built-in random formula writer, so the whole loop can be tested with no LLM.
"""
from __future__ import annotations

import json
import os
import random
import re
import shlex
import subprocess
import time
from pathlib import Path


def out_file(round_dir: Path, agent: int) -> Path:
    return round_dir / f"agent_{agent}.json"


def _spawn(spec, brief: Path, log: Path):
    a = spec.agents
    cmd = a.command.format(brief=str(brief), model=a.model, reasoning=a.reasoning)
    return subprocess.Popen(shlex.split(cmd, posix=os.name != "nt"), stdout=open(log, "w"), stderr=subprocess.STDOUT)


def run_agents(spec, round_dir: Path, briefs: dict[int, Path], round: int, log=print, lang=None) -> int:
    """Run every agent. Returns how many delivered a file."""
    a = spec.agents
    if a.mode == "mock":
        for j, brief in briefs.items():
            rng = random.Random(round * 1000 + j)
            rows = [{"idea": "mock agent", "formula": mock_formula(rng, lang)} for _ in range(a.per_agent)]
            out_file(round_dir, j).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        return len(briefs)

    def delivered():
        return sum(1 for j in briefs if out_file(round_dir, j).exists() and out_file(round_dir, j).stat().st_size > 2)

    for attempt in range(a.retries + 1):
        todo = [j for j in briefs if not out_file(round_dir, j).exists()]
        procs = [_spawn(spec, briefs[j], round_dir / f"agent_{j}.log") for j in todo]
        deadline = time.time() + a.timeout_min * 60
        for p in procs:
            try:
                p.wait(timeout=max(1.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                p.kill()
        n = delivered()
        if n >= min(a.min_delivered, len(briefs)):
            return n
        if attempt < a.retries:
            log(f"  only {n} of {len(briefs)} agents delivered (provider down?). "
                f"Waiting {a.backoff_min} min, retry {attempt + 1}/{a.retries}")
            time.sleep(a.backoff_min * 60)
    return delivered()


def _parse(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("["), text.rfind("]")
        if a >= 0 and b > a:
            return json.loads(text[a:b + 1])
        raise


def collect(round_dir: Path, agents: list[int], log=print) -> list[dict]:
    """Read every agent file. Returns [{agent, formula, idea}], tolerant of small format slips."""
    out = []
    for j in agents:
        f = out_file(round_dir, j)
        if not f.exists():
            continue
        try:
            rows = _parse(f.read_text(encoding="utf-8", errors="replace"))
        except Exception as e:
            log(f"  agent {j}: file is not valid JSON ({e})")
            continue
        if isinstance(rows, dict):
            rows = rows.get("formulas") or rows.get("strategies") or list(rows.values())
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, str):
                row = {"formula": row}
            if isinstance(row, dict) and isinstance(row.get("formula"), str) and row["formula"].strip():
                out.append({"agent": j, "formula": row["formula"].strip(),
                            "idea": str(row.get("idea") or row.get("hypothesis") or "")[:500]})
    return out


# ------------------------------------------------------------------ mock agent

_BASES = ["returns", "gap", "intraday", "range", "intraday-gap", "volume/(adv20+1)", "close/ts_mean(close,{w})",
          "ts_resid(returns,mkt,{w})", "amihud", "log(dollar_volume+1)", "(close-low)/(high-low+0.001)",
          "returns-peer_mean(returns,63,5)", "abs(gap)", "where(mkt<0,returns,0)"]
_TS = ["ts_mean({x},{w})", "ts_std({x},{w})", "ts_rank({x},{w})", "ts_zscore({x},{w})", "ts_slope({x},{w})",
       "ts_ir({x},{w})", "ts_skew({x},{w})", "decay_linear({x},{w})", "ts_downside_std({x},{w})",
       "ts_ema({x},{w})", "ts_median({x},{w})", "ts_autocorr({x},{w},1)", "ts_r2({x},{w})",
       "ts_mean_if({x},mkt<0,{w})", "ts_max_drawdown(close,{w})", "ts_beta(returns,mkt,{w})",
       "ts_corr({x},volume/(adv20+1),{w})", "days_since({x}>ts_max(ts_delay({x},1),{w}))"]
_WINDOWS = [10, 21, 42, 63, 126, 189, 252]
_BUILTIN = None   # filled on first use


def mock_formula(rng: random.Random, lang=None) -> str:
    """A random formula. With a Language it uses the data's extra fields and labels too, and
    only returns formulas that are inside the search space."""
    global _BUILTIN
    if _BUILTIN is None:
        from .data import ALL_FIELDS
        _BUILTIN = set(ALL_FIELDS)
    extra = sorted(lang.fields - _BUILTIN) if lang is not None else []
    labels = sorted(lang.labels) if lang is not None else []

    def leg():
        if extra and rng.random() < 0.3:
            x = rng.choice(extra)
            body = rng.choice([x, f"ts_delta({x},{rng.choice(_WINDOWS)})", f"ts_zscore({x},{rng.choice(_WINDOWS)})"])
        else:
            x = rng.choice(_BASES).format(w=rng.choice(_WINDOWS))
            body = rng.choice(_TS).format(x=x, w=rng.choice(_WINDOWS))
        sign = rng.choice(["", "-1*"])
        if labels and rng.random() < 0.25:
            return f"group_rank({sign}{body},{rng.choice(labels)})"
        return f"rank({sign}{body})"

    for _ in range(50):
        f = leg()
        roll = rng.random()
        if roll < 0.35:
            f = f"{f}*{leg()}"
        elif roll < 0.45:
            f = f"rank(neutralize({f},ts_beta(returns,mkt,126)))"
        if lang is None:
            return f
        try:
            lang.parse(f)
            return f
        except ValueError:
            continue
    return "rank(returns)"
