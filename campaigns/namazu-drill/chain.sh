#!/bin/bash
# namazu-drill start-up: free re-screen of earlier formulas (at most SCREEN_MIN minutes) ->
# seed rounds (no agent sessions) -> hand over to the conductor, which keeps the loop running.
C=/root/workspace/KumoriAlpha2/campaigns/namazu-drill
PY=/root/workspace/KumoriAlpha2/.venv/bin/python
SCREEN_MIN=${SCREEN_MIN:-110}
log() { echo "[$(date '+%m-%d %T')] chain: $*" >> $C/compose.log; }
T0=$(date +%s)
active() { systemctl is-active -q kumori2-namazu-screen0 || systemctl is-active -q kumori2-namazu-screen1 || systemctl is-active -q kumori2-namazu-screen2; }
while active && [ $(( $(date +%s) - T0 )) -lt $(( SCREEN_MIN * 60 )) ]; do sleep 30; done
if active; then log "re-screen time limit reached; stopping it (formulas are screened best-first, the rest are skipped)"; systemctl stop kumori2-namazu-screen0 kumori2-namazu-screen1 kumori2-namazu-screen2; fi
while systemctl is-active -q kumori2-namazu-agree; do sleep 30; done
N=$($PY $C/preflight/make_seeds.py | tail -1)
log "re-screen: $(tr -d '\n ' < $C/preflight/screen_summary.json)"
FIRST=$N; [ "$N" -lt 1 ] && FIRST=2
log "starting the conductor: $N free seed round(s), then agent rounds"
FIRST_CHECK=$FIRST MAX_HOURS=${MAX_HOURS:-48} exec $C/conductor.sh
