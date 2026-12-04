"""Live status page for a campaign. Rewrites <campaign>/run/site/index.html every 20 seconds from
loop.log, compose.log and the store (read-only; no price data is loaded), so the dashboard shows
what is happening DURING a round. The full dashboard the loop builds at the end of each round is
shown underneath. Usage: live_status.py <campaign folder>"""
import html, json, os, re, sqlite3, subprocess, sys, time
C = os.path.abspath(sys.argv[1]); name = os.path.basename(C)
site = C + "/run/site"; os.makedirs(site, exist_ok=True)
if not os.path.islink(site + "/board"):
    os.symlink("../dashboard", site + "/board")
def tail(path, n):
    try:
        return open(path, errors="replace").read().splitlines()[-n:]
    except OSError:
        return []
def active(unit):
    return subprocess.run(["systemctl", "is-active", "-q", unit]).returncode == 0
def q(sql):
    try:
        db = sqlite3.connect(f"file:{C}/run/kumori.db?mode=ro", uri=True, timeout=2)
        return db.execute(sql).fetchall()
    except sqlite3.Error:
        return None
while True:
    loop = tail(C + "/loop.log", 400)
    started = [l for l in loop if re.search(r"round \d+ started", l)]
    done = [l for l in loop if re.search(r"round \d+ done", l)]
    cur = re.search(r"round (\d+)", started[-1]).group(1) if started else "-"
    in_round = bool(started) and (not done or loop.index(started[-1]) > loop.index(done[-1]))
    running = active(f"kumori2-{name}")
    paused = os.path.exists(C + "/run/PAUSE"); stop = os.path.exists(C + "/run/STOP")
    if not running: state = "stopped" if stop else "not running (the conductor restarts it within a few minutes)" if active(f"kumori2-{name}-conductor") else "not running"
    elif in_round: state = f"round {cur} in progress"
    elif paused: state = "between rounds: combining the pool and checking the blend"
    elif not loop: state = "loading data and running the self-test"
    else: state = "starting the next round"
    stage = loop[-1][11:].strip() if loop else "no log yet"
    t = q("select count(*), sum(status='tested'), sum(sharpe>=0.5), max(sharpe) from trials")
    pool = q("select count(*) from leaderboard where state='pool'")
    rounds = q("select count(*) from rounds where finished is not null")
    comps = q("select id, created, n, is_sharpe, val_sharpe, state, oos_sharpe from composites order by id desc limit 8") or []
    lab = {"failed_is": "below the 1.2 blend bar on 2005-2019", "failed_val": "failed the 2020-2022 check", "pending_oos": "PASSED 2020-2022, waiting for the cloud test", "failed_oos": "failed the cloud test", "active": "PASSED the cloud test"}
    cloud = "on (agreement test passed)" if os.path.exists(C + "/run/CLOUD_OK") else "OFF: the QuantConnect agreement test has not passed; blends that pass 2020-2022 wait in a queue"
    f = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"
    rows = "".join(f"<tr><td>{c[0]}</td><td>{c[1]}</td><td>{c[2]}</td><td>{f(c[3])}</td><td>{f(c[4])}</td><td>{html.escape(lab.get(c[5], c[5]))}</td><td>{f(c[6])}</td></tr>" for c in comps)
    comp_log = [l for l in tail(C + "/compose.log", 300) if not re.search(r"cloud backtest .*%|not visible|validation run|in-sample run|out-of-sample run|backtest started|Running as unit", l)][-12:]
    board = os.path.exists(C + "/run/dashboard/index.html") and os.path.getsize(C + "/run/dashboard/index.html") > 2000
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="20"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{name} live</title><style>body{{font:14px system-ui,sans-serif;margin:18px;background:#0f1419;color:#d8dee9}}h2{{margin:0 0 4px}}.k{{display:inline-block;margin:8px 22px 8px 0}}.k b{{display:block;font-size:22px;color:#fff}}
pre{{background:#161c24;padding:10px;border-radius:6px;overflow-x:auto;font-size:12px;line-height:1.45}}table{{border-collapse:collapse}}td,th{{padding:4px 12px;border-bottom:1px solid #2a3340;text-align:left}}.s{{color:#8fbcbb}}.w{{color:#ebcb8b}}iframe{{width:100%;height:1400px;border:1px solid #2a3340;background:#fff;margin-top:8px}}</style></head><body>
<h2>{name}: live status</h2><div class="s">updated {time.strftime('%Y-%m-%d %H:%M:%S')} (refreshes every 20 seconds)</div>
<div class="k">State<b>{html.escape(state)}</b></div><div class="k">Rounds finished<b>{rounds[0][0] if rounds else 0}</b></div>
<div class="k">Formulas tested<b>{(t[0][1] or 0) if t else 0}</b></div><div class="k">Sharpe 0.5 or better<b>{(t[0][2] or 0) if t else 0}</b></div>
<div class="k">Best single Sharpe<b>{f(t[0][3]) if t else '-'}</b></div><div class="k">In the pool<b>{pool[0][0] if pool else 0}</b></div>
<p>Now: {html.escape(stage)}</p><p class="w">Cloud submissions: {html.escape(cloud)}</p>
<h3>Blends checked (newest first)</h3><table><tr><th>#</th><th>when</th><th>members</th><th>2005-2019 Sharpe</th><th>2020-2022 Sharpe</th><th>result</th><th>cloud Sharpe</th></tr>{rows or '<tr><td colspan=7>none yet: the first blend is built after the seed round</td></tr>'}</table>
<h3>Round log (last 25 lines)</h3><pre>{html.escape(chr(10).join(loop[-25:]) or 'no lines yet')}</pre>
<h3>Blend and cloud log</h3><pre>{html.escape(chr(10).join(comp_log) or 'no lines yet')}</pre>
<h3>Full dashboard (rebuilt at the end of each round)</h3>{'<iframe src="board/index.html"></iframe>' if board else '<p>It appears when the first round finishes.</p>'}
</body></html>"""
    tmp = site + "/index.html.tmp"; open(tmp, "w").write(page); os.replace(tmp, site + "/index.html")
    time.sleep(20)
