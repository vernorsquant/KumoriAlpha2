"""The single campaign script: settings dictionary + custom_constraints, run end to end with
extra fields, an index universe, signal-weighted allocation and the signal-shuffle test."""
import copy
import importlib.util
import subprocess
import sys

import numpy as np

from kumori import fieldbuild as fb
from kumori.cli import run_campaign
from kumori.store import Store

from conftest import ROOT


def load_script():
    spec = importlib.util.spec_from_file_location("campaign_script", ROOT / "campaign.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sector_cap(weights, ctx):
    sector = ctx.field("sector")
    gross = np.abs(weights).sum()
    for code in np.unique(sector[np.isfinite(sector)]):
        inside = sector == code
        if np.abs(weights[inside]).sum() > 0.25 * gross > 0:
            weights[inside] *= 0.25 * gross / np.abs(weights[inside]).sum()
    return weights


def other_constraint(weights, ctx):
    return weights * 0.5


def test_the_shipped_script_checks_and_selftests():
    for cmd in ("check", "selftest"):
        r = subprocess.run([sys.executable, str(ROOT / "campaign.py"), cmd], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    assert "selftest PASSED" in r.stdout
    assert load_script().custom_constraints(np.ones(3), None).tolist() == [1, 1, 1]


def test_campaign_from_script_settings(full_panel, tmp_path, capsys):
    fb.write_fields(tmp_path / "fields", full_panel.dates, full_panel.tickers, dict(full_panel.extra),
                    {"book_to_price": {"doc": "book value / market cap"}, "vix": {"doc": "VIX, lagged one day"}},
                    ["sector"], {"sector": {str(i): f"Sector {i}" for i in range(1, 7)}})
    s = copy.deepcopy(load_script().SETTINGS)
    s["run"].update(name="script test", workdir=str(tmp_path / "work"))
    s["data"]["fields_path"] = str(tmp_path / "fields")
    s["universe"]["mode"] = "index"
    s["search"].update(exclude_functions=["ts_kurt"], exclude_fields=["amihud"])
    s["allocation"].update(style="signal_weighted", mode="market_neutral", normalize="zscore",
                           gross_long=0.5, gross_short=0.5, rebalance_days=42)
    s["constraints"].update(max_weight=0.06, net_exposure=[-0.1, 0.1])
    s["gates"].update(dsr_min=0.3, beta_max=1.5, perm_p_max=0.6, perm_runs=40, perm_method="signal",
                      oos_sharpe_min=0.3)
    s["agents"].update(count=3, per_agent=10)
    args = dict(script=str(ROOT / "campaign.py"))

    assert run_campaign(s, sector_cap, argv=["check"], **args) == 0
    out = capsys.readouterr().out
    assert "Custom constraints: YES" in out and "index members (in_sp500)" in out
    assert "weight in proportion" in out and "which stock gets which score" in out
    assert "extra: book_to_price, in_sp500, sector, vix" in out

    assert run_campaign(s, sector_cap, argv=["selftest"], **args) == 0
    assert "selftest PASSED" in capsys.readouterr().out
    assert run_campaign(s, sector_cap, argv=["loop", "--rounds", "2"], **args) == 0
    capsys.readouterr()

    store = Store(tmp_path / "work" / "kumori.db")
    tested = store.trials("status='tested'")
    assert len(tested) > 20 and len(store.rounds()) == 2
    formulas = " ".join(t["formula"] for t in store.trials())
    assert "group_rank(" in formulas and ("book_to_price" in formulas or "vix" in formulas)
    assert "ts_kurt" not in " ".join(t["formula"] for t in tested)
    assert any(t["perm_runs"] for t in tested), "no trial reached the permutation test"
    store.close()

    brief = (tmp_path / "work" / "rounds" / "r0002" / "brief_0.txt").read_text(encoding="utf-8")
    assert "THE SIZE OF A SCORE MATTERS" in brief and "index members" in brief
    assert "group_rank(x, sector)" in brief and "book_to_price: book value / market cap" in brief
    assert "sector: sector  (label: only inside group_rank / group_neutralize)" in brief
    language = brief.split("LANGUAGE")[1].split("OPERATOR USAGE")[0]
    assert "ts_kurt" not in language and "amihud" not in language

    # a hand-off schedule for a whole-universe book holds many names, long and short
    jobs = list((tmp_path / "work" / "lean_jobs").glob("trial_*/schedule.json"))
    if jobs:
        import json
        row = json.loads(jobs[0].read_text())["schedule"][0]["weights"]
        assert len(row) > 20 and min(row.values()) < 0 < max(row.values())

    # the same campaign with a different constraint function is refused
    assert run_campaign(s, other_constraint, argv=["status"], **args) == 2
    assert "not be comparable" in capsys.readouterr().err
    # a typo in the settings is caught
    s["allocation"]["rebalance_dayz"] = 5
    assert run_campaign(s, sector_cap, argv=["status"], **args) == 2
    assert "rebalance_dayz" in capsys.readouterr().err
