"""Re-screen every formula kappa-ford tested through namazu-drill's settings, mining window
(2005-2019) only. Free: no agent sessions. Resumable. Usage: screen.py <shard> <n_shards>"""
import copy, importlib.util, json, os, sqlite3, sys, time
import numpy as np
REPO = "/root/workspace/KumoriAlpha2"; C = REPO + "/campaigns/namazu-drill"
sys.path.insert(0, REPO)
m = importlib.util.spec_from_file_location("bl", C + "/campaign.py"); camp = importlib.util.module_from_spec(m); m.loader.exec_module(camp)
from kumori.spec import spec_from_dict
from kumori import qc_cloud as qc
shard, n = int(sys.argv[1]), int(sys.argv[2])
S = copy.deepcopy(camp.SETTINGS); S["run"]["workdir"] = f"/root/.hermes/cache/scratch/nz_preflight/screen_{shard}"
spec = spec_from_dict(S, C, camp.custom_constraints)
out = f"{C}/preflight/screen_{shard}.jsonl"
done = set()
if os.path.exists(out):
    done = {json.loads(l)["id"] for l in open(out) if l.strip()}
db = sqlite3.connect(f"file:{REPO}/campaigns/kappa-ford/run/kumori.db?mode=ro", uri=True)
rows = db.execute("select id, formula, sharpe, canonical from trials where status='tested' order by sharpe desc").fetchall()
seen, todo = set(), []
for i, f, s, c in rows:
    if (c or f) in seen: continue
    seen.add(c or f)
    if i % n == shard and i not in done: todo.append((i, f, s))
def sh(r):
    r = np.asarray(r, float); return float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if len(r) > 2 and r.std() > 1e-12 else 0.0
def one(spec, f):
    _, r, st = qc.member_run(spec, f, "is")
    return np.asarray(r, np.float32), {k: float(v) for k, v in st.items() if isinstance(v, (int, float))}
print(f"shard {shard}: {len(todo)} to run, {len(done)} already done", flush=True)
t0 = time.time()
with open(out, "a") as fh:
    for k, (i, f, s) in enumerate(todo):
        qc._wait_for_memory(lambda x: print(x, flush=True), need_mb=2200)
        try:
            r, st = qc.in_child(one, spec, f)
            blocks = [sh(x) for x in np.array_split(r, 5)]
            rec = {"id": i, "old": s, "sharpe": sh(r), "pos": int(sum(b > 0 for b in blocks)), "to": st.get("turnover", 0), "beta": st.get("beta", 0)}
            if rec["sharpe"] >= 0.4:
                np.save(f"{C}/preflight/ret/{i}.npy", r)
        except Exception as ex:
            rec = {"id": i, "old": s, "error": str(ex)[:200]}
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        if (k + 1) % 50 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {k + 1}/{len(todo)}  {(time.time() - t0) / (k + 1):.1f}s each", flush=True)
print("done", flush=True)
