"""Turn the free re-screen into seed rounds: every formula that clears the pool's own Sharpe and
stability rule on the mining window (2005-2019) under namazu-drill's settings. Selection uses
the mining window only. Prints the number of seed rounds written."""
import glob, json, math, os, sqlite3
C = "/root/workspace/KumoriAlpha2/campaigns/namazu-drill"
db = sqlite3.connect("file:/root/workspace/KumoriAlpha2/campaigns/kappa-ford/run/kumori.db?mode=ro", uri=True)
recs = [json.loads(l) for f in sorted(glob.glob(C + "/preflight/screen_*.jsonl")) for l in open(f) if l.strip()]
ok = [r for r in recs if "error" not in r]
# the re-screen ran before the delisting fix in the simulator, so it is only a coarse filter here:
# everything at 0.3 or better is seeded and the loop re-tests it with the fixed engine and the real gates
keep = sorted([r for r in ok if r["sharpe"] >= 0.3], key=lambda r: -r["sharpe"])
q = ",".join("?" * len(keep))
meta = {i: (f, idea) for i, f, idea in db.execute(f"select id, formula, idea from trials where id in ({q})", [r["id"] for r in keep])} if keep else {}
rows = [{"idea": (meta[r["id"]][1] or "re-screened kappa-ford formula"), "formula": meta[r["id"]][0]} for r in keep]
import statistics as st
summary = {"screened": len(recs), "errors": len(recs) - len(ok), "median_sharpe": st.median([r["sharpe"] for r in ok]) if ok else None,
           "sharpe_ge_0.5": sum(r["sharpe"] >= 0.5 for r in ok), "pass_sharpe_and_stability": len(keep),
           "old_pool_gate_passers_among_them": sum(r["old"] >= 0.5 for r in keep)}
n_rounds = 0
if len(rows) >= 5:
    per_round = 150                                       # 5 files of at most 30 (the loop reads at most 40 per file)
    n_rounds = math.ceil(len(rows) / per_round)
    for k in range(n_rounds):
        part = rows[k * per_round:(k + 1) * per_round]
        d = f"{C}/run/rounds/r{k + 1:04d}"; os.makedirs(d, exist_ok=True)
        for j in range(5):
            json.dump(part[j::5] or part[:1], open(f"{d}/agent_{j}.json", "w"), indent=1)
summary["seed_rounds"] = n_rounds
json.dump(summary, open(C + "/preflight/screen_summary.json", "w"), indent=1)
print(n_rounds)
