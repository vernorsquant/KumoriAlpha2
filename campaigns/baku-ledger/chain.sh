#!/bin/bash
# baku-ledger, zero agent cost: wait for the free re-screen -> write seed rounds -> run only
# those rounds -> combine the pool -> validation -> cloud test (only while run/CLOUD_OK exists).
C=/root/workspace/KumoriAlpha2/campaigns/baku-ledger
PY=/root/workspace/KumoriAlpha2/.venv/bin/python
log() { echo "[$(date '+%m-%d %T')] chain: $*" >> $C/compose.log; }
while systemctl is-active -q kumori2-baku-screen0 || systemctl is-active -q kumori2-baku-screen1 || systemctl is-active -q kumori2-baku-screen2; do sleep 30; done
for s in 0 1 2; do grep -q '^done' $C/preflight/screen_$s.out || { log "re-screen shard $s did not finish; stopping here"; exit 1; }; done
N=$($PY $C/preflight/make_seeds.py | tail -1)
log "re-screen finished: $(tr -d '\n ' < $C/preflight/screen_summary.json)"
if [ "$N" -lt 1 ]; then log "fewer than 5 formulas clear the pool rule under the new settings; no loop started"; exit 0; fi
log "starting $N seed round(s); no agent sessions are used"
systemd-run --unit=kumori2-baku-ledger -p Nice=5 -p MemoryHigh=6G -p MemoryMax=6500M \
  /bin/bash -c "cd $C && exec $PY -u campaign.py loop --rounds $N >> loop.log 2>&1" >> $C/compose.log 2>&1
sleep 60
while systemctl is-active -q kumori2-baku-ledger; do sleep 30; done
if ! grep -q "round $N done" $C/loop.log; then log "loop ended before round $N finished; see loop.log"; exit 1; fi
log "seed rounds done: $(grep "round $N done" $C/loop.log | tail -1)"
cd $C && timeout 14400 $PY -u build_and_cloud.py >> compose.log 2>&1
log "finished"
