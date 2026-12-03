"""Preflight for baku-ledger: mining window (2010-2019) only. Runs kappa-ford's pool formulas and
the hand-written insider/holdings seeds through the new campaign's settings in a scratch
workdir. Writes nothing to any campaign store and never opens 2020 or later."""
import copy, importlib.util, json, sqlite3, sys, time
import numpy as np
REPO = "/root/workspace/KumoriAlpha2"; C = REPO + "/campaigns/baku-ledger"
sys.path.insert(0, REPO)
m = importlib.util.spec_from_file_location("bl", C + "/campaign.py"); camp = importlib.util.module_from_spec(m); m.loader.exec_module(camp)
from kumori.spec import spec_from_dict
from kumori import qc_cloud as qc
S = copy.deepcopy(camp.SETTINGS); S["run"]["workdir"] = "/root/.hermes/cache/scratch/bl_preflight/work"
spec = spec_from_dict(S, C, camp.custom_constraints)
out = open(C + "/preflight/preflight.txt", "a")
def log(s=""):
    line = f"[{time.strftime('%H:%M:%S')}] {s}"; print(line, flush=True); out.write(line + "\n"); out.flush()
def sh(r):
    r = np.asarray(r, float); return float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if len(r) > 2 and r.std() > 1e-12 else 0.0
def one(spec, f):
    sched, r, st = qc.member_run(spec, f, "is")
    return np.asarray(r, np.float32), {k: float(v) for k, v in st.items() if isinstance(v, (int, float))}
db = sqlite3.connect(f"file:{REPO}/campaigns/kappa-ford/run/kumori.db?mode=ro", uri=True)
old = [(f"kf{r[0]}", r[1]) for r in db.execute("select t.id, t.formula from leaderboard l join trials t on t.id=l.trial_id where l.state='pool' order by t.id")]
new = [(f"new{i:02d}", x["formula"]) for i, x in enumerate(json.load(open(C + "/preflight/new_data_seeds.json")))]
res = {}
for group, items in (("new-data seeds", new), ("kappa-ford pool formulas", old)):
    log(f"{group}: {len(items)} formulas")
    for k, (name, f) in enumerate(items):
        qc._wait_for_memory(log, need_mb=2500)
        try:
            r, st = qc.in_child(one, spec, f)
        except Exception as ex:
            log(f"  {name} FAILED: {str(ex)[:200]}  | {f[:90]}"); continue
        nb = 5; blocks = [sh(x) for x in np.array_split(r, nb)]
        res[name] = dict(group=group, formula=f, r=r, sharpe=sh(r), pos=sum(b > 0 for b in blocks), to=st.get("turnover", 0), beta=st.get("beta", 0), names=st.get("avg_names", 0), gross=st.get("avg_gross", 0))
        if group.startswith("new"):
            log(f"  {name} Sharpe {sh(r):5.2f} blocks+ {res[name]['pos']}/5 turnover {res[name]['to']:.1f} beta {res[name]['beta']:+.2f} names {res[name]['names']:.0f} | {f[:100]}")
        elif (k + 1) % 20 == 0: log(f"  {k + 1}/{len(items)}")
log("")
for group in ("new-data seeds", "kappa-ford pool formulas", None):
    sel = {k: v for k, v in res.items() if group is None or v["group"] == group}
    s = np.array([v["sharpe"] for v in sel.values()])
    ok = {k: v for k, v in sel.items() if v["sharpe"] >= 0.5 and v["pos"] >= 4}
    log(f"{group or 'ALL'}: {len(sel)} run; Sharpe median {np.median(s):.2f}, >=0.5: {(s >= 0.5).sum()}, <=0: {(s <= 0).sum()}; would pass Sharpe+stability: {len(ok)}")
    if len(ok) >= 2:
        R = np.column_stack([v["r"] for v in ok.values()]).astype(float); Cm = np.corrcoef(R, rowvar=False); n = len(ok)
        log(f"   blend of those {n}: mining Sharpe {sh(R.mean(1)):.2f}, average pairwise correlation {(Cm.sum() - n) / (n * (n - 1)):.2f}")
        if group is None:
            a = [k for k in ok if k.startswith("new")]; b = [k for k in ok if k.startswith("kf")]
            if a and b:
                ra = np.mean([ok[k]["r"] for k in a], 0); rb = np.mean([ok[k]["r"] for k in b], 0)
                log(f"   correlation between the new-data blend ({len(a)}) and the old-formula blend ({len(b)}): {np.corrcoef(ra, rb)[0, 1]:.2f}")
            bench = None
log(f"book check: average gross {np.mean([v['gross'] for v in res.values()]):.2f}, average |beta| {np.mean([abs(v['beta']) for v in res.values()]):.3f}, max |beta| {max(abs(v['beta']) for v in res.values()):.3f}")
json.dump({k: {x: v[x] for x in ('group', 'formula', 'sharpe', 'pos', 'to', 'beta')} for k, v in res.items()}, open(C + "/preflight/preflight.json", "w"), indent=1)
log("done")
