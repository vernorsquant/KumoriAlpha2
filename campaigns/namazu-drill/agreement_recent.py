"""Cloud agreement test for namazu-drill: one fixed formula on the MINING window (2015-2019)
through QuantConnect, compared with the engine. Touches no validation or out-of-sample data
and writes nothing to the store. Creates run/CLOUD_OK only if every condition holds."""
import importlib.util, json, sys, time
import numpy as np
REPO = "/root/workspace/KumoriAlpha2"; C = REPO + "/campaigns/namazu-drill"
sys.path.insert(0, REPO)
m = importlib.util.spec_from_file_location("c", C + "/campaign.py"); c = importlib.util.module_from_spec(m); m.loader.exec_module(c)
from kumori.spec import spec_from_dict
from kumori import qc_cloud as Q
import copy as _cp
S = _cp.deepcopy(c.SETTINGS); S["data"]["in_sample"] = ["2015-01-01", "2019-12-31"]   # recent slice of the mining window: the names the 2023-2026 cloud test will trade are mostly alive here
spec = spec_from_dict(S, C, c.custom_constraints)
def log(s): print(f"[{time.strftime('%m-%d %H:%M:%S')}] agreement: {s}", flush=True)
formula = "neutralize(zscore(winsorize(ts_ir(ebit_to_assets, 756), 3)), log_mcap)"
Q._wait_for_memory(log, 2800, 10800)
sched, r, st = Q.in_child(Q.member_run, spec, formula, "is")
r = np.asarray(r, float); eng = float(r.mean() / r.std(ddof=1) * np.sqrt(252))
names = float(np.mean([len(x["weights"]) for x in sched]))
log(f"engine 2015-2019: Sharpe {eng:.2f}, {len(sched)} rebalances, {names:.0f} names held on average")
out = Q.cloud_backtest(spec, Q.QCClient(spec.lean.cloud_organization, spec.lean.cloud_credentials), "agreement", Q.pack(spec, sched, "is", "agreement"), log)
keep = {k: out.get(k) for k in ("cloud_sharpe", "cloud_orders", "weight_coverage", "rebalances", "order_errors", "untraded_count", "cloud_cagr_pct", "cloud_drawdown_pct", "untraded_top")}
log("cloud 2015-2019: " + json.dumps(keep))
cs = out.get("cloud_sharpe")
checks = {"statistics present": cs is not None,
          "Sharpe within 0.25 of the engine": cs is not None and abs(cs - eng) <= 0.25,
          "weight traded above 95%": (out.get("weight_coverage") or 0) > 0.95,
          "no rejected orders": (out.get("order_errors") or 0) == 0,
          "orders per rebalance at least 60% of names held": (out.get("cloud_orders") or 0) / max(len(sched), 1) >= 0.6 * names}
for k, v in checks.items(): log(f"  {'pass' if v else 'FAIL'}: {k}")
json.dump({"engine_sharpe": eng, "checks": checks, **keep}, open(C + "/preflight/agreement_recent.json", "w"), indent=1)
if all(checks.values()):
    open(C + "/run/CLOUD_OK", "w").close(); log("PASSED: cloud runs switched on (run/CLOUD_OK created)")
else:
    log("NOT PASSED: cloud runs stay off; combinations that pass validation will wait")
