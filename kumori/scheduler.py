"""Scheduler: which territory and target each agent gets this round.

Territories that keep producing new ideas (new clusters) get picked more often. A territory
whose last three uses produced no new cluster is rested. Unused territories go first.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

RETIRE_AFTER = 3            # uses in a row with no new cluster


def load_territories(only=None) -> list[dict]:
    """All territories, or just the named ones (the [search] territories setting)."""
    terr = json.loads((Path(__file__).parent / "territories.json").read_text(encoding="utf-8"))
    if only:
        missing = sorted(set(only) - {t["name"] for t in terr})
        if missing:
            raise ValueError(f"[search] territories names unknown territory(ies): {', '.join(missing)}")
        terr = [t for t in terr if t["name"] in set(only)]
    return terr


def territory_stats(store) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    for r in store.territory_log():
        s = stats.setdefault(r["territory"], {"uses": 0, "received": 0, "tested": 0, "new_clusters": 0,
                                               "passed": 0, "recent": []})
        s["uses"] += 1
        for k in ("received", "tested", "new_clusters", "passed"):
            s[k] += r[k] or 0
        s["recent"].append(r["new_clusters"] or 0)
    for s in stats.values():
        last = s["recent"][-RETIRE_AFTER:]
        s["rested"] = len(last) == RETIRE_AFTER and sum(last) == 0
        s["yield"] = (sum(last) + 1.0) / (len(last) + 1.0)      # new clusters per recent use, smoothed
    return stats


def pick_territories(store, count: int, rng: random.Random, only=None) -> list[dict]:
    terr = load_territories(only)
    stats = territory_stats(store)
    fresh = [t for t in terr if t["name"] not in stats]
    rng.shuffle(fresh)
    # new-operator territories first among the unused ones: that is where unexplored ground is
    fresh.sort(key=lambda t: t.get("origin") != "v2")
    chosen = fresh[:count]
    if len(chosen) < count:
        used = [t for t in terr if t["name"] in stats and not stats[t["name"]]["rested"]]
        if len(used) < count - len(chosen):                       # everything is rested: bring all back
            used = [t for t in terr if t["name"] in stats]
        pool = list(used)
        while pool and len(chosen) < count:
            weights = [stats[t["name"]]["yield"] for t in pool]
            pick = rng.choices(range(len(pool)), weights=weights)[0]
            chosen.append(pool.pop(pick))
    while len(chosen) < count:                                    # more agents than territories
        chosen.append(rng.choice(terr))
    return chosen


def pick_target(board: list, under_used: list[str], agent: int, rng: random.Random) -> str:
    """Odd agents (when a leaderboard exists) aim away from one entry; the rest aim at unused operators."""
    if board and agent % 2 == 1:
        k = rng.randrange(len(board))
        return (f"Build formulas whose returns would be UNCORRELATED with leaderboard entry #{k + 1} "
                f"({board[k]['formula']}). Use different inputs and a different mechanism, not a variation of it.")
    picks = rng.sample(under_used, min(4, len(under_used))) if under_used else []
    if picks:
        return ("Break new ground with operators and fields that have barely been tried. Build at least half of "
                f"your formulas around: {', '.join(picks)}.")
    return "Cover parts of your territory that the already-covered list below does not touch."


def plan_round(spec, store, state: dict, rng: random.Random) -> list[dict]:
    from .prompts import usage_text
    under = usage_text(state["usage"], state.get("lang"))[1]
    territories = pick_territories(store, spec.agents.count, rng, spec.search.territories)
    return [{"agent": j, "territory": t, "target": pick_target(state["board"], under, j, rng)}
            for j, t in enumerate(territories)]
