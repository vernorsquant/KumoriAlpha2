"""Diagnostics for the failed kappa-ford combination. Reads the store read-only, writes only
into this folder and a scratch workdir. Nothing here touches the out-of-sample window
(2023 onward) and nothing is written to the campaign store.

  python diag.py val   by-year breakdown of dead combination 8 on the validation window
                       (2020-2022), plus two what-if arms: no turnover cap, warm-started book
  python diag.py is    mining window only (2010-2019): the 59 pool formulas re-run with the
                       shared defensive tilt projected out of every book
"""
import copy, importlib.util, json, re, shutil, sqlite3, sys, time
import numpy as np

REPO = "/root/workspace/KumoriAlpha2"
C = REPO + "/campaigns/kappa-ford"
OUT = C + "/diag"
sys.path.insert(0, REPO)
_m = importlib.util.spec_from_file_location("kf_campaign", C + "/campaign.py")
camp = importlib.util.module_from_spec(_m); _m.loader.exec_module(camp)
from kumori.spec import spec_from_dict            # noqa: E402
from kumori.backtest import Engine                # noqa: E402
from kumori import qc_cloud as qc                 # noqa: E402

STAGE = sys.argv[1]
LOG = open(f"{OUT}/diag_{STAGE}.txt", "a")


def log(s=""):
    line = f"[{time.strftime('%H:%M:%S')}] {s}"
    print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


def make_spec(hook):
    S = copy.deepcopy(camp.SETTINGS)
    S["run"]["workdir"] = f"/root/.hermes/cache/scratch/kf_diag/work_{STAGE}"
    return spec_from_dict(S, C, hook)


def one(spec, formula, window, extra):
    """Daily returns, dates and stats of one formula over one window (runs in a forked child)."""
    keep = sorted(set(qc.formula_fields(formula, spec.data.fields_path)) | set(extra))
    s2 = copy.deepcopy(spec)
    tmp = qc._slim_fields(spec.data.fields_path, keep, spec.workdir) if keep else None
    s2.data.fields_path = tmp or ""
    try:
        e = Engine(s2, window=window)
        res = e.run(formula)
        st = {k: float(v) for k, v in res.stats.items() if isinstance(v, (int, float))}
        return (np.asarray(res.returns, np.float32),
                np.asarray(res.dates).astype("datetime64[D]").astype(np.int64), st)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def proj_hook(cols):
    """Remove the book's exposure to the listed characteristics by projection (least squares
    on the names held), then restore the gross. Uses only the decision day and earlier."""
    def hook(weights, ctx):
        w = weights.copy()
        live = np.flatnonzero(w != 0)
        if len(live) < 50:
            return w
        r = np.nan_to_num(ctx.history("returns", 252))
        mk = ctx.history("mkt", 252)[:, 0]
        mm = mk - mk.mean()
        feats = {"beta": (mm @ (r - r.mean(0))) / (mm @ mm + 1e-12)}
        if "vol" in cols:
            feats["vol"] = np.log(r.std(0) + 1e-6)
        if "size" in cols:
            feats["size"] = ctx.field("log_mcap")
        if "prof" in cols:
            feats["prof"] = ctx.field("ebit_to_assets")
        X = [np.ones(len(live))]
        for k in cols:
            x = feats[k][live]
            ok = np.isfinite(x)
            if ok.sum() < 20:
                continue
            sd = x[ok].std()
            z = np.where(ok, np.clip((x - x[ok].mean()) / (sd + 1e-12), -3, 3), 0.0)
            X.append(z)
        X = np.column_stack(X)
        g0 = np.abs(w[live]).sum()
        coef, *_ = np.linalg.lstsq(X, w[live], rcond=None)
        wn = w[live] - X @ coef
        g1 = np.abs(wn).sum()
        if g1 > 0:
            wn *= g0 / g1
        w[live] = wn
        return w
    return hook


def sharpe(r):
    r = np.asarray(r, float)
    return float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if len(r) > 2 and r.std() > 1e-12 else 0.0


TAGS = {"low beta / low vol": r"ts_beta\(returns, mkt, (252|756)\) -|ts_downside_std|-ts_std\(returns|ts_max_drawdown|neutralize\(ts_beta",
        "quality (fundamentals)": r"fcf|roe|roic|gross_margin|ebit|sales_to_price|debt_to_equity",
        "share issuance": r"share_issuance",
        "intraday vs overnight": r"close / open|intraday|gap",
        "macro-conditioned": r"curve_|vix|credit_|breadth|dispersion"}


def run_arm(name, spec, ids, formulas, window, extra=()):
    R, D, ST = [], None, []
    t0 = time.time()
    for k, i in enumerate(ids):
        qc._wait_for_memory(log, need_mb=2500)
        try:
            r, d, st = qc.in_child(one, spec, formulas[i], window, list(extra))
        except Exception as ex:
            log(f"  {name}: trial {i} failed: {ex}")
            r, d, st = None, None, {}
        R.append(r); ST.append(st)
        if d is not None:
            D = d
        if (k + 1) % 10 == 0 or k + 1 == len(ids):
            log(f"  {name}: {k + 1}/{len(ids)} done ({time.time() - t0:.0f}s)")
    good = [j for j, r in enumerate(R) if r is not None and len(r) == len(D)]
    M = np.column_stack([R[j] for j in good]).astype(float)
    gids = [ids[j] for j in good]
    np.savez_compressed(f"{OUT}/{STAGE}_{name}.npz", ids=np.array(gids), dates=D, returns=M.astype(np.float32),
                        stats=json.dumps([ST[j] for j in good]))
    return gids, D.astype("datetime64[D]"), M, [ST[j] for j in good]


def by_year(dates, combo, M, lo=None):
    yrs = dates.astype("datetime64[Y]").astype(int) + 1970
    for y in sorted(set(yrs)):
        if lo and y < lo:
            continue
        m = yrs == y
        log(f"    {y}: Sharpe {sharpe(combo[m]):6.2f}   return {100 * (np.prod(1 + combo[m]) - 1):6.2f}%   "
            f"members positive {100 * (M[m].mean(0) > 0).mean():3.0f}%")


db = sqlite3.connect(f"file:{C}/run/kumori.db?mode=ro", uri=True)

if STAGE == "val":
    ids = json.loads(db.execute("select members from composites where id=8").fetchone()[0])
    q = ",".join("?" * len(ids))
    rows = db.execute(f"select id, formula, sharpe from trials where id in ({q})", ids).fetchall()
    formulas = {r[0]: r[1] for r in rows}; is_sh = {r[0]: r[2] for r in rows}
    log(f"validation breakdown of combination 8 ({len(ids)} members); recorded validation Sharpe -0.616")
    arms = {}
    base = make_spec(camp.custom_constraints)
    arms["base"] = run_arm("base", base, ids, formulas, "val")
    nocap = make_spec(camp.custom_constraints); nocap.constraints.max_turnover = 0.0
    arms["nocap"] = run_arm("nocap", nocap, ids, formulas, "val")
    warm = make_spec(camp.custom_constraints); warm.data.validation = ["2019-01-02", "2022-12-31"]
    arms["warm"] = run_arm("warm", warm, ids, formulas, "val")
    label = {"base": "as the campaign ran it", "nocap": "no turnover cap",
             "warm": "book already invested on 2020-01-01 (simulation started a year earlier)"}
    for a, (gids, D, M, ST) in arms.items():
        keep = D >= np.datetime64("2020-01-01")
        D, M = D[keep], M[keep]
        combo = M.mean(1)
        log("")
        log(f"ARM {a}: {label[a]}  ({len(gids)} members)")
        log(f"  2020-2022 combined Sharpe {sharpe(combo):.2f}, total return {100 * (np.prod(1 + combo) - 1):.2f}%, "
            f"average member turnover {np.mean([s.get('turnover', 0) for s in ST]):.2f}x a year")
        by_year(D, combo, M)
        if a == "base":
            log("  by half-year:")
            h = (D.astype("datetime64[M]").astype(int) // 6)
            for x in sorted(set(h)):
                m = h == x
                log(f"    {str(D[m][0])[:7]}..{str(D[m][-1])[:7]}: return {100 * (np.prod(1 + combo[m]) - 1):6.2f}%  Sharpe {sharpe(combo[m]):6.2f}")
            log("  by theme (a formula can sit in several):")
            yrs = D.astype("datetime64[Y]").astype(int) + 1970
            for t, p in TAGS.items():
                idx = [j for j, i in enumerate(gids) if re.search(p, formulas[i])]
                if idx:
                    sub = M[:, idx].mean(1)
                    log(f"    {t:24s} n={len(idx):2d}  2020 {sharpe(sub[yrs == 2020]):6.2f}  2021 {sharpe(sub[yrs == 2021]):6.2f}  "
                        f"2022 {sharpe(sub[yrs == 2022]):6.2f}  all {sharpe(sub):6.2f}")
            ms = np.array([sharpe(M[:, j]) for j in range(M.shape[1])])
            isv = np.array([is_sh[i] for i in gids])
            log(f"  members: median validation Sharpe {np.median(ms):.2f}, positive {100 * (ms > 0).mean():.0f}%, "
                f"correlation of mining Sharpe with validation Sharpe {np.corrcoef(isv, ms)[0, 1]:.2f}")
            C_ = np.corrcoef(M, rowvar=False)
            log(f"  average pairwise correlation in 2020-2022: {(C_.sum() - len(gids)) / (len(gids) * (len(gids) - 1)):.2f} (mining window 0.30)")
            order = np.argsort(ms)
            for j in list(order[:5]) + list(order[-5:]):
                log(f"    trial {gids[j]:5d}  mining {isv[j]:5.2f} -> validation {ms[j]:6.2f}  {formulas[gids[j]][:110]}")

elif STAGE == "is":
    rows = db.execute("select t.id, t.formula, t.sharpe from leaderboard l join trials t on t.id=l.trial_id "
                      "where l.state='pool' order by t.id").fetchall()
    ids = [r[0] for r in rows]; formulas = {r[0]: r[1] for r in rows}; stored = {r[0]: r[2] for r in rows}
    log(f"mining-window test (2010-2019) on the {len(ids)} pool formulas")
    extra = ["log_mcap", "ebit_to_assets"]
    arms = {}
    arms["base"] = run_arm("base", make_spec(camp.custom_constraints), ids, formulas, "is")
    arms["beta"] = run_arm("beta", make_spec(proj_hook(["beta"])), ids, formulas, "is", extra)
    arms["all"] = run_arm("all", make_spec(proj_hook(["beta", "vol", "size", "prof"])), ids, formulas, "is", extra)
    label = {"base": "as the campaign ran it (beta-balanced legs)",
             "beta": "market beta removed by projection only (control for the method)",
             "all": "market beta, volatility, size and profitability removed"}
    eps = [("2011-07-22", "2011-10-03", "2011 selloff"), ("2015-12-01", "2016-02-11", "early-2016 selloff"),
           ("2016-02-12", "2016-12-30", "2016 junk rally"), ("2018-10-01", "2018-12-24", "late-2018 selloff"),
           ("2018-12-26", "2019-04-30", "2019 rebound")]
    base_combo = None
    for a, (gids, D, M, ST) in arms.items():
        combo = M.mean(1)
        ms = np.array([sharpe(M[:, j]) for j in range(M.shape[1])])
        Cm = np.corrcoef(M, rowvar=False)
        w = np.linalg.eigvalsh(Cm)
        log("")
        log(f"ARM {a}: {label[a]}  ({len(gids)} formulas)")
        if a == "base":
            diff = np.array([ms[j] - stored[i] for j, i in enumerate(gids)])
            log(f"  check against the store: largest difference in member Sharpe {np.abs(diff).max():.3f}")
            base_combo = combo
        log(f"  member Sharpe: median {np.median(ms):.2f}, mean {ms.mean():.2f}; >= 0.5: {(ms >= 0.5).sum()}, >= 0.3: {(ms >= 0.3).sum()}, <= 0: {(ms <= 0).sum()}")
        log(f"  blend of all: Sharpe {sharpe(combo):.2f}; average pairwise correlation {(Cm.sum() - len(gids)) / (len(gids) * (len(gids) - 1)):.2f}; "
            f"largest common component {100 * w[-1] / w.sum():.0f}% of variance; turnover {np.mean([s.get('turnover', 0) for s in ST]):.2f}x")
        if base_combo is not None and a != "base" and len(combo) == len(base_combo):
            log(f"  correlation of this blend with the campaign's blend: {np.corrcoef(combo, base_combo)[0, 1]:.2f}")
        by_year(D, combo, M)
        for lo, hi, nm in eps:
            m = (D >= np.datetime64(lo)) & (D <= np.datetime64(hi))
            log(f"    {nm:20s} blend return {100 * (np.prod(1 + combo[m]) - 1):6.2f}%")
        top = np.argsort(-ms)[:8]
        for j in top:
            log(f"    trial {gids[j]:5d}  campaign {stored[gids[j]]:5.2f} -> this arm {ms[j]:5.2f}  {formulas[gids[j]][:100]}")
log("")
log("done")
