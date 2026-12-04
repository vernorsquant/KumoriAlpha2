"""Dashboard: one self-contained HTML page, rebuilt after every round.

Written to <workdir>/dashboard/index.html. No server and no external files: open it in a
browser. It reloads itself every five minutes. Everything on it is in-sample except the
out-of-sample column of the leaderboard and the count of out-of-sample runs used.
"""
from __future__ import annotations

import collections
import html
import math
import time
from pathlib import Path

import numpy as np

from . import leaderboard, prompts, scheduler
from .simulate import DAYS, perf_stats
from .store import LIVE

CSS = """
:root{color-scheme:light;--plane:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;
--grid:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,.10);--s1:#2a78d6;--s2:#eb6834;--seq:#2a78d6;
--pos:#e34948;--neg:#2a78d6;--mid:#f0efec;--good:#0ca30c;--warn:#fab219;--crit:#d03b3b;--goodtext:#006300}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--plane:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;
--ink2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);--s1:#3987e5;
--s2:#d95926;--seq:#3987e5;--pos:#e66767;--neg:#3987e5;--mid:#383835;--goodtext:#0ca30c}}
*{box-sizing:border-box}body{margin:0;background:var(--plane);color:var(--ink);
font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1240px;margin:0 auto;padding:28px 24px 60px}
h1{font-size:22px;margin:0 0 2px;font-weight:650}h2{font-size:15px;margin:0 0 2px;font-weight:650}
.sub{color:var(--ink2);margin:0 0 14px;font-size:13px}.note{color:var(--muted);font-size:12px}
.grid{display:grid;gap:14px;margin-bottom:14px}.tiles{grid-template-columns:repeat(auto-fit,minmax(140px,1fr))}
.two{grid-template-columns:repeat(auto-fit,minmax(420px,1fr))}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:16px 18px;min-width:0}
.tile .label{color:var(--ink2);font-size:12.5px}.tile .value{font-size:26px;font-weight:650;line-height:1.2}
.tile .hint{color:var(--muted);font-size:12px}
table{border-collapse:collapse;width:100%;font-size:13px}th{text-align:left;color:var(--ink2);font-weight:550;
border-bottom:1px solid var(--axis);padding:6px 10px 6px 0;white-space:nowrap}
td{padding:7px 10px 7px 0;border-bottom:1px solid var(--grid);vertical-align:top}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.scroll{overflow-x:auto}.f{font-family:ui-monospace,Consolas,monospace;font-size:12px;word-break:break-all;max-width:520px}
.idea{color:var(--ink2);font-size:12px;margin-top:3px}
.st{white-space:nowrap}.st i{font-style:normal;margin-right:5px}.st.good i{color:var(--good)}.st.wait i{color:var(--muted)}
svg{display:block;width:100%;height:auto;overflow:visible}svg text{fill:var(--muted);font-size:11px}
svg .lab{fill:var(--ink2)}svg .val{fill:var(--ink);font-variant-numeric:tabular-nums}
.legend{display:flex;gap:16px;font-size:12.5px;color:var(--ink2);margin:4px 0 6px}
.legend span::before{content:"";display:inline-block;width:14px;height:2px;margin:0 6px 3px 0;background:var(--c)}
.hit{fill:transparent}.hit:hover,.hit:focus{fill:var(--ink);fill-opacity:.05;outline:none}
.mark:hover,.mark:focus{filter:brightness(1.12);outline:none}
#tip{position:fixed;pointer-events:none;background:var(--surface);border:1px solid var(--border);border-radius:8px;
padding:7px 10px;font-size:12.5px;box-shadow:0 4px 14px rgba(0,0,0,.14);white-space:pre-line;display:none;z-index:9;
max-width:340px;color:var(--ink)}
.empty{color:var(--muted);padding:18px 0}.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.chips span{border:1px solid var(--border);border-radius:999px;padding:1px 9px;font-size:12px;color:var(--ink2);
font-family:ui-monospace,Consolas,monospace}
"""
JS = """
const tip=document.getElementById('tip');
function show(e,el){tip.textContent=el.dataset.tip;tip.style.display='block';
const x=(e.clientX||el.getBoundingClientRect().left)+14,y=(e.clientY||el.getBoundingClientRect().top)+14;
tip.style.left=Math.min(x,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=Math.min(y,innerHeight-tip.offsetHeight-8)+'px';
const c=el.dataset.cx&&el.ownerSVGElement.querySelector('.cross');
if(c){c.setAttribute('x1',el.dataset.cx);c.setAttribute('x2',el.dataset.cx);c.style.display='block'}}
function hide(el){tip.style.display='none';const c=el.ownerSVGElement&&el.ownerSVGElement.querySelector('.cross');
if(c)c.style.display='none'}
document.querySelectorAll('[data-tip]').forEach(el=>{el.addEventListener('pointermove',e=>show(e,el));
el.addEventListener('focus',e=>show(e,el));el.addEventListener('pointerleave',()=>hide(el));
el.addEventListener('blur',()=>hide(el))});
"""


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def num(v, d=2, dash="–") -> str:
    return dash if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:,.{d}f}"


def _ticks(lo, hi, n=4):
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10) * mag
    start = math.floor(lo / step) * step
    out = []
    v = start
    while v <= hi + step * 0.5:
        out.append(round(v, 10))
        v += step
    return out


def line_chart(xs, series, fmt="{:.2f}", height=230, zero_based=False) -> str:
    """xs: labels; series: [(name, css color var, values)]. One tooltip lists every series."""
    W, H, L, R, Tp, B = 640, height, 46, 70, 10, 26
    n = len(xs)
    if n < 2:
        return '<div class="empty">Not enough data yet.</div>'
    vals = [v for _, _, ys in series for v in ys if v is not None and math.isfinite(v)]
    lo, hi = min(vals), max(vals)
    if zero_based:
        lo = min(lo, 0.0)
    ticks = _ticks(lo, hi)
    lo, hi = ticks[0], ticks[-1]
    X = lambda i: L + (W - L - R) * i / (n - 1)
    Y = lambda v: Tp + (H - Tp - B) * (1 - (v - lo) / (hi - lo))
    out = [f'<svg viewBox="0 0 {W} {H}" role="img">']
    for t in ticks:
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="var(--grid)"/>'
                   f'<text x="{L - 8}" y="{Y(t) + 3.5:.1f}" text-anchor="end">{esc(fmt.format(t))}</text>')
    for i in sorted({0, n // 2, n - 1}):
        anchor = "start" if i == 0 else "end" if i == n - 1 else "middle"
        out.append(f'<text x="{X(i):.1f}" y="{H - 6}" text-anchor="{anchor}">{esc(xs[i])}</text>')
    ends = []
    for name, color, ys in series:
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(ys) if v is not None and math.isfinite(v))
        out.append(f'<polyline points="{pts}" fill="none" stroke="var({color})" stroke-width="2" '
                   f'stroke-linejoin="round" stroke-linecap="round"/>')
        out.append(f'<circle cx="{X(n - 1):.1f}" cy="{Y(ys[-1]):.1f}" r="4" fill="var({color})" '
                   f'stroke="var(--surface)" stroke-width="2"/>')
        ends.append([Y(ys[-1]), name, ys[-1]])
    ends.sort()
    for k in range(1, len(ends)):                                 # keep end labels from overlapping
        if ends[k][0] - ends[k - 1][0] < 13:
            ends[k][0] = ends[k - 1][0] + 13
    for y, name, v in ends:
        label = fmt.format(v) if len(series) == 1 else f"{name} {fmt.format(v)}"
        out.append(f'<text class="val" x="{X(n - 1) + 9:.1f}" y="{y + 4:.1f}">{esc(label)}</text>')
    out.append(f'<line class="cross" y1="{Tp}" y2="{H - B}" stroke="var(--axis)" style="display:none"/>')
    w = (W - L - R) / (n - 1)
    for i in range(n):
        tip = xs[i] + "\n" + "\n".join(f"{fmt.format(ys[i])}  {name}" for name, _, ys in series)
        out.append(f'<rect class="hit" tabindex="0" x="{X(i) - w / 2:.1f}" y="{Tp}" width="{w:.2f}" '
                   f'height="{H - Tp - B}" data-cx="{X(i):.1f}" data-tip="{esc(tip)}"/>')
    out.append("</svg>")
    legend = ""
    if len(series) > 1:
        legend = '<div class="legend">' + "".join(
            f'<span style="--c:var({c})">{esc(nm)}</span>' for nm, c, _ in series) + "</div>"
    return legend + "".join(out)


def bar_chart(rows, fmt="{:,.0f}", label_w=170) -> str:
    """rows: [(label, value, tooltip)]. Horizontal bars, value at the tip."""
    if not rows:
        return '<div class="empty">Nothing yet.</div>'
    W, bar, gap = 640, 16, 10
    H = len(rows) * (bar + gap) + 4
    top = max(v for _, v, _ in rows) or 1
    span = W - label_w - 70
    out = [f'<svg viewBox="0 0 {W} {H}" role="img">',
           f'<line x1="{label_w}" x2="{label_w}" y1="0" y2="{H}" stroke="var(--axis)"/>']
    for k, (label, v, tip) in enumerate(rows):
        y = k * (bar + gap) + 4
        w = max(span * v / top, 0)
        r = min(4, w / 2)
        path = (f"M{label_w},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{bar - 2 * r} "
                f"a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z") if w > 0 else ""
        out.append(f'<text class="lab" x="{label_w - 8}" y="{y + bar - 4}" text-anchor="end">{esc(label)}</text>')
        if path:
            out.append(f'<path class="mark" tabindex="0" d="{path}" fill="var(--seq)" data-tip="{esc(tip)}"/>')
        out.append(f'<text class="val" x="{label_w + w + 7:.1f}" y="{y + bar - 4}">{esc(fmt.format(v))}</text>')
    out.append("</svg>")
    return "".join(out)


def heatmap(labels, C) -> str:
    n = len(labels)
    cell = max(34, min(58, 520 // max(n, 1)))
    L, Tp = 64, 22
    W, H = L + n * cell + 6, Tp + n * cell + 6
    out = [f'<svg viewBox="0 0 {W} {H}" style="max-width:{W}px" role="img">']
    for i, lab in enumerate(labels):
        out.append(f'<text class="lab" x="{L - 8}" y="{Tp + i * cell + cell / 2 + 4}" text-anchor="end">{esc(lab)}</text>')
        out.append(f'<text class="lab" x="{L + i * cell + cell / 2}" y="{Tp - 8}" text-anchor="middle">{esc(lab)}</text>')
        for j in range(n):
            v = float(C[i, j])
            pct = min(abs(v), 1.0) * 100
            fill = f"color-mix(in oklab, var({'--pos' if v >= 0 else '--neg'}) {pct:.0f}%, var(--mid))"
            ink = "#ffffff" if abs(v) >= 0.6 else "var(--ink)"
            tip = f"{labels[i]} vs {labels[j]}\n{v:.2f} correlation of daily returns"
            out.append(f'<rect class="mark" tabindex="0" x="{L + j * cell + 1}" y="{Tp + i * cell + 1}" width="{cell - 2}" '
                       f'height="{cell - 2}" rx="3" fill="{fill}" data-tip="{esc(tip)}"/>'
                       f'<text x="{L + j * cell + cell / 2}" y="{Tp + i * cell + cell / 2 + 4}" text-anchor="middle" '
                       f'style="fill:{ink};pointer-events:none;font-variant-numeric:tabular-nums">{v:.2f}</text>')
    out.append("</svg>")
    return "".join(out)


def tile(label, value, hint="") -> str:
    return (f'<div class="card tile"><div class="label">{esc(label)}</div><div class="value">{esc(value)}</div>'
            f'<div class="hint">{esc(hint)}</div></div>')


def _thin(dates, *series, target=220):
    step = max(1, len(dates) // target)
    idx = list(range(0, len(dates), step))
    if idx[-1] != len(dates) - 1:
        idx.append(len(dates) - 1)
    return [str(dates[i]) for i in idx], [[float(s[i]) for i in idx] for s in series]


def build(spec, store, engine=None) -> Path:
    g = spec.gates
    rounds = store.rounds()
    last = rounds[-1] if rounds else None
    status = collections.Counter(r["status"] for r in store.trials(cols="status"))
    gates = collections.Counter(r["gate"] for r in store.trials("status='tested'", cols="gate"))
    active = store.board(("active",))
    pending = store.board(("pending_oos",))
    board_all = store.board(("active", "pending_oos", "failed_oos", "dropped", "replaced"))
    states = collections.Counter(e["state"] for e in board_all)
    received = sum(status.values())
    tested = status.get("tested", 0)

    tiles = "".join([
        tile("Rounds finished", f"{len(rounds):,}"),
        tile("Formulas received", f"{received:,}", f"{received - tested:,} rejected before a backtest"),
        tile("Backtested", f"{tested:,}", "these count as trials"),
        tile("Distinct ideas", f"{(last['n_clusters'] if last else 0):,}", "clusters of similar strategies"),
        tile("Luck bar", num(last["sr0_annual"] if last else None), "in-sample Sharpe to beat"),
        tile("On leaderboard", f"{len(active):,}", f"{len(pending):,} waiting for out-of-sample"),
        tile("Out-of-sample runs used", f"{store.oos_run_count():,}",
             f"{states.get('failed_oos', 0):,} failed the {g.oos_sharpe_min:g} floor"),
    ])

    # ---- pool and combined strategies (pool mode)
    pool_html = ""
    if g.pool:
        import json as _json
        from . import compose
        pool = store.board(("pool",))
        combos = compose.rows(store)
        tiles += tile("In the pool", f"{len(pool):,}", "stable formulas waiting to be combined")
        crow = "".join(
            f'<tr><td class="n">{c["id"]}</td><td>{esc(c["created"])}</td>'
            f'<td>{esc(compose.KINDS.get(c["kind"] or "all", c["kind"] or ""))}</td><td class="n">{c["n"]}</td>'
            f'<td class="n">{num(c["avg_corr"])}</td><td class="n">{num(c["is_sharpe"])}</td>'
            f'<td class="n">{num(c["val_sharpe"])}</td><td class="n">{num(c["oos_sharpe"])}</td>'
            f'<td>{esc({"failed_is": "Below the in-sample floor", "failed_val": "Failed validation", "pending_oos": "Waiting for the cloud run", "failed_oos": "Failed out of sample", "active": "PASSED out of sample"}.get(c["state"], c["state"]))}</td></tr>'
            for c in combos)
        ctable = ('<div class="scroll"><table><tr><th class="n">#</th><th>Built</th><th>Blend</th><th class="n">Members</th>'
                  '<th class="n">Avg corr</th><th class="n">In-sample Sharpe</th><th class="n">Validation Sharpe</th>'
                  '<th class="n">Cloud OOS Sharpe</th><th>Status</th></tr>' + crow + '</table></div>') if combos else \
            '<div class="empty">No combination built yet.</div>'
        prow = "".join(
            f'<tr><td class="n">{e["trial_id"]}</td><td><div class="f">{esc(e["formula"])}</div>'
            f'<div class="idea">{esc(e["idea"] or "")}</div></td><td>{esc(e["territory"] or "")}</td>'
            f'<td class="n">{num(e["sharpe"])}</td><td class="n">{num(e["turnover"], 1)}x</td>'
            f'<td class="n">{num(e["max_corr"])}</td></tr>' for e in sorted(pool, key=lambda e: -e["sharpe"]))
        ptable = ('<div class="scroll"><table><tr><th class="n">Trial</th><th>Formula and idea</th><th>Territory</th>'
                  '<th class="n">Sharpe</th><th class="n">Turnover / yr</th><th class="n">Max corr</th></tr>'
                  + prow + '</table></div>') if pool else '<div class="empty">The pool is empty.</div>'
        pool_html = (f'<div class="grid"><div class="card"><h2>Combined strategies</h2><p class="sub">Blends of the pool, each held as one book. '
                     f'Gates: in-sample Sharpe {g.combo_sharpe_min:g}, validation {spec.data.validation[0][:4]}-{spec.data.validation[1][:4]} '
                     f'Sharpe {g.val_sharpe_min:g}, QuantConnect cloud out-of-sample Sharpe {g.oos_sharpe_min:g}</p>{ctable}</div></div>'
                     f'<div class="grid"><div class="card"><h2>Pool</h2><p class="sub">Formulas with in-sample Sharpe at least '
                     f'{g.is_sharpe_min:g}, positive in {g.min_positive_blocks} of {g.n_blocks} blocks, passing the shuffle test</p>{ptable}</div></div>')

    # ---- leaderboard table
    rows = []
    for k, e in enumerate(list(active) + list(pending)):
        st = ('<span class="st good"><i>&#10003;</i>On leaderboard</span>' if e["state"] == "active"
              else '<span class="st wait"><i>&#9719;</i>Waiting for out-of-sample</span>')
        rows.append(
            f'<tr><td class="n">{k + 1}</td><td class="n">{e["trial_id"]}</td>'
            f'<td><div class="f">{esc(e["formula"])}</div><div class="idea">{esc(e["idea"] or "")}</div></td>'
            f'<td class="n">{num(e["dsr"], 3)}</td><td class="n">{num(e["sharpe"])}</td>'
            f'<td class="n">{num(e["beta"])}</td><td class="n">{num(e["turnover"], 1)}x</td>'
            f'<td class="n">{num(e["max_corr"])}</td><td class="n">{num(e["perm_p"], 3)}</td>'
            f'<td class="n">{num(e["oos_sharpe"])}</td><td>{st}</td></tr>')
    table = ('<div class="scroll"><table><tr><th class="n">#</th><th class="n">Trial</th><th>Formula and idea</th>'
             '<th class="n">DSR</th><th class="n">Sharpe</th><th class="n">Beta</th><th class="n">Turnover / yr</th>'
             '<th class="n">Max corr</th><th class="n">Shuffle p</th><th class="n">OOS Sharpe</th><th>Status</th></tr>'
             + "".join(rows) + "</table></div>") if rows else \
        '<div class="empty">Nothing has passed every gate yet.</div>'

    # ---- portfolio
    port_html = corr_html = '<div class="empty">Appears once a strategy is on the leaderboard.</div>'
    port_sub = "Equal weight across leaderboard strategies, in-sample"
    bench = engine.bench if engine is not None else None
    port = leaderboard.portfolio(store, bench)
    if port["n"]:
        dates = store.dates()
        eq = np.cumprod(1 + port["returns"])
        series = [("Portfolio", "--s1", eq)]
        if bench is not None:
            series.append((spec.data.benchmark, "--s2", np.cumprod(1 + np.nan_to_num(bench))))
        xs, ys = _thin(dates, *[s[2] for s in series])
        port_html = line_chart(xs, [(s[0], s[1], y) for s, y in zip(series, ys)], fmt="{:.2f}x")
        port_sub = (f"Equal weight across {port['n']} leaderboard strategies, in-sample. Sharpe {port['sharpe']:.2f}, "
                    f"beta {port['beta']:.2f}, worst drawdown {port['max_drawdown']:.0%}. Growth of 1.")
        if port["n"] > 1:
            corr_html = heatmap([f"#{i}" for i in port["ids"]], port["corr"]) + \
                f'<p class="note">Average pairwise correlation {port["avg_corr"]:.2f}. The gate keeps every pair under {g.corr_max:g}.</p>'
        else:
            corr_html = '<div class="empty">Needs at least two strategies.</div>'

    # ---- search progress
    rx = [f"round {r['round']}" for r in rounds]
    bar_chart_html = line_chart(rx, [("Luck bar", "--s1", [r["sr0_annual"] or 0.0 for r in rounds])], zero_based=True)
    ideas_html = line_chart(rx, [("Distinct ideas", "--s1", [float(r["n_clusters"] or 0) for r in rounds])],
                            fmt="{:,.0f}", zero_based=True)

    # ---- funnel
    after_beta = tested - gates.get("beta", 0)
    after_sharpe = after_beta - gates.get("sharpe", 0) - gates.get("blocks", 0)
    after_dsr = after_sharpe - gates.get("dsr", 0)
    after_corr = after_dsr - gates.get("corr", 0) - gates.get("oos_dead", 0)
    after_perm = gates.get("passed", 0)
    oos_pass = states.get("active", 0) + states.get("replaced", 0) + sum(
        1 for e in board_all if e["state"] == "dropped" and e["oos_sharpe"] is not None)
    funnel = [("Received", received, "Every formula the agents wrote"),
              ("New idea, backtested", tested, f"{status.get('duplicate', 0)} repeats, {status.get('near_copy', 0)} near-copies, "
                                               f"{status.get('invalid', 0)} invalid, {status.get('flat', 0)} with no portfolio"),
              (f"Beta under {g.beta_max:g}", after_beta, f"{gates.get('beta', 0)} failed the beta gate"),
              *([(f"In-sample Sharpe {g.is_sharpe_min:g}+", after_sharpe, f"{gates.get('sharpe', 0)} failed the Sharpe floor, {gates.get('blocks', 0)} were not stable across blocks")] if g.is_sharpe_min > 0 else []),
              *([(f"DSR at least {g.dsr_min:g}", after_dsr, f"{gates.get('dsr', 0)} failed the DSR gate")] if g.dsr_min > 0 else []),
              ("Different from leaderboard", after_corr, f"{gates.get('corr', 0)} too correlated with an entry, "
                                                         f"{gates.get('oos_dead', 0)} copies of an out-of-sample failure"),
              (f"Shuffle test p under {g.perm_p_max:g}", after_perm, f"{gates.get('perm', 0)} failed the shuffle test"),
              (f"Out-of-sample Sharpe {g.oos_sharpe_min:g}+", oos_pass, f"{states.get('failed_oos', 0)} failed; "
                                                                        f"{states.get('pending_oos', 0)} still waiting")]
    funnel_html = bar_chart([(a, b, f"{b:,}  {a}\n{c}") for a, b, c in funnel], label_w=200)

    # ---- territories
    tstats = scheduler.territory_stats(store)
    trs = "".join(
        f'<tr><td>{esc(name)}</td><td class="n">{s["uses"]}</td><td class="n">{s["received"]}</td>'
        f'<td class="n">{s["tested"]}</td><td class="n">{s["new_clusters"]}</td><td class="n">{s["passed"]}</td>'
        f'<td>{"Resting: no new idea in its last 3 uses" if s["rested"] else "In rotation"}</td></tr>'
        for name, s in sorted(tstats.items(), key=lambda kv: -kv[1]["new_clusters"]))
    terr_html = ('<div class="scroll"><table><tr><th>Territory</th><th class="n">Rounds</th><th class="n">Formulas</th>'
                 '<th class="n">Backtested</th><th class="n">New ideas</th><th class="n">Passed in-sample</th><th>Status</th></tr>'
                 + trs + "</table></div>") if trs else '<div class="empty">No rounds yet.</div>'

    # ---- operator usage
    usage = prompts.operator_usage(store, engine.lang if engine is not None else None)
    items = sorted(usage["functions"] + usage["fields"], key=lambda x: -x[1])
    used_rows = [(k, share * 100, f"{share:.0%} of formulas use {k}\n{c:,} of {usage['n']:,}") for k, c, share in items[:14] if c]
    never = [k for k, c, _ in items if c == 0]
    usage_html = bar_chart(used_rows, fmt="{:.0f}%", label_w=150)
    if never:
        usage_html += ('<p class="note" style="margin:10px 0 0">Never used yet</p><div class="chips">'
                       + "".join(f"<span>{esc(k)}</span>" for k in never) + "</div>")

    a = spec.allocation
    book = (f"top {a.n_long}" + (f" / bottom {a.n_short}" if a.n_short else "") + f", {a.weighting} weight"
            if a.style == "top_n" else f"every stock weighted by its {a.normalize} score")
    setup = (f"{a.mode.replace('_', ' ')}, {book}, rebalance every {a.rebalance_days} days, in-sample "
               f"{spec.data.in_sample[0]} to {spec.data.in_sample[1]}")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="30">
<title>KumoriAlpha: {esc(spec.run.name)}</title><style>{CSS}</style></head><body><main>
<h1>KumoriAlpha: {esc(spec.run.name)}</h1>
<p class="sub">{esc(setup)}. Updated {time.strftime('%Y-%m-%d %H:%M')}.</p>
<div class="grid tiles">{tiles}</div>
{pool_html}
<div class="grid"><div class="card"><h2>Leaderboard</h2>
<p class="sub">Strategies that passed every in-sample gate. DSR is recomputed after every round, so entries can drop off.</p>{table}</div></div>
<div class="grid two"><div class="card"><h2>Leaderboard as one portfolio</h2><p class="sub">{esc(port_sub)}</p>{port_html}</div>
<div class="card"><h2>How alike the leaderboard strategies are</h2><p class="sub">Correlation of daily in-sample returns</p>{corr_html}</div></div>
<div class="grid two"><div class="card"><h2>Luck bar by round</h2>
<p class="sub">Best in-sample Sharpe expected from luck alone, given everything tried so far</p>{bar_chart_html}</div>
<div class="card"><h2>Distinct ideas by round</h2><p class="sub">Clusters of similar strategies among all backtested formulas</p>{ideas_html}</div></div>
<div class="grid two"><div class="card"><h2>Where formulas stop</h2><p class="sub">All rounds. Each bar is how many got this far</p>{funnel_html}</div>
<div class="card"><h2>Operator and field usage</h2><p class="sub">Share of backtested formulas using each</p>{usage_html}</div></div>
<div class="grid"><div class="card"><h2>Territories</h2>
<p class="sub">A new idea is a cluster with no member from an earlier round</p>{terr_html}</div></div>
<p class="note">Out-of-sample results are never shown to the agents. This page reloads every five minutes.</p>
</main><div id="tip"></div><script>{JS}</script></body></html>"""
    out = spec.workdir / "dashboard" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
