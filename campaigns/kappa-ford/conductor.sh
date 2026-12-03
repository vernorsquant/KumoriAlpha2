#!/bin/bash
# Keeps kappa-ford running unattended.
#  - after round 2 (the seed rounds) and then every 3 rounds: hold the loop at the round
#    boundary, combine the pool, check it, send passers to the cloud (if run/CLOUD_OK exists),
#    release the loop
#  - when the capped first loop (10 rounds) ends, start an uncapped one
#  - stop everything after MAX_HOURS, or when run/STOP appears
C=/root/workspace/KumoriAlpha2/campaigns/kappa-ford
PY=/root/workspace/KumoriAlpha2/.venv/bin/python
MAX_HOURS=${MAX_HOURS:-12}
END=$(( $(date +%s) + MAX_HOURS * 3600 ))
log() { echo "[$(date +%T)] conductor: $*" >> $C/compose.log; }
loop_alive() { systemctl is-active -q kumori2-kappa-ford || systemctl is-active -q kumori2-kappa-ford-b; }
n=2
log "started; will run for up to $MAX_HOURS hours"
while [ $(date +%s) -lt $END ] && [ ! -f $C/run/STOP ]; do
  if ! loop_alive; then
    if grep -q "selftest failed\|cannot start" $C/loop.log 2>/dev/null && ! grep -q "round 1 done" $C/loop.log; then log "loop cannot start; giving up"; exit 1; fi
    log "loop is not running; starting an uncapped loop"
    systemd-run --unit=kumori2-kappa-ford-b -p Nice=5 -p Restart=on-failure -p RestartSec=300 -p MemoryHigh=6G -p MemoryMax=6500M \
      /bin/bash -c "cd $C && exec $PY -u campaign.py loop --rounds 0 >> loop.log 2>&1" >> $C/compose.log 2>&1
    sleep 120
  fi
  if grep -q "round $n started" $C/loop.log 2>/dev/null && [ ! -f $C/run/PAUSE ] && ! grep -q "round $n done" $C/loop.log; then
    touch $C/run/PAUSE
  fi
  if grep -q "round $n done" $C/loop.log 2>/dev/null; then
    touch $C/run/PAUSE
    log "round $n done: combining the pool"
    cd $C && timeout 7200 $PY -u build_and_cloud.py >> compose.log 2>&1
    rm -f $C/run/PAUSE
    n=$(( n + 3 ))
    # skip checkpoints that have already gone by
    while grep -q "round $n done" $C/loop.log 2>/dev/null; do n=$(( n + 3 )); done
  fi
  sleep 30
done
touch $C/run/STOP; rm -f $C/run/PAUSE
log "time limit or STOP reached: the loop stops at the next round boundary"
