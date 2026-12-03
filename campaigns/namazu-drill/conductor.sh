#!/bin/bash
# Keeps namazu-drill testing formulas without supervision.
#  - starts the loop whenever it is not running (first start, crash, restart)
#  - after round FIRST_CHECK and then every 3 rounds: hold the loop at the round boundary, combine the
#    pool, check it on the mining and validation windows, send passers to the cloud only while
#    run/CLOUD_OK exists, release the loop
#  - stops everything after MAX_HOURS, or when run/STOP appears
C=/root/workspace/KumoriAlpha2/campaigns/namazu-drill
PY=/root/workspace/KumoriAlpha2/.venv/bin/python
MAX_HOURS=${MAX_HOURS:-48}
END=$(( $(date +%s) + MAX_HOURS * 3600 ))
log() { echo "[$(date '+%m-%d %T')] conductor: $*" >> $C/compose.log; }
n=${FIRST_CHECK:-2}
log "started; will run for up to $MAX_HOURS hours; first combine after round $n"
while [ $(date +%s) -lt $END ] && [ ! -f $C/run/STOP ]; do
  if ! systemctl is-active -q kumori2-namazu-drill; then
    if grep -q "selftest failed\|cannot start" $C/loop.log 2>/dev/null && ! grep -q "round 1 done" $C/loop.log; then log "loop cannot start; giving up"; exit 1; fi
    log "loop is not running; starting it"
    systemctl reset-failed kumori2-namazu-drill 2>/dev/null
    systemd-run --unit=kumori2-namazu-drill -p Nice=5 -p Restart=on-failure -p RestartSec=300 -p MemoryHigh=6G -p MemoryMax=6500M \
      /bin/bash -c "cd $C && exec $PY -u campaign.py loop --rounds 0 >> loop.log 2>&1" >> $C/compose.log 2>&1
    sleep 120
  fi
  if grep -q "round $n started" $C/loop.log 2>/dev/null && [ ! -f $C/run/PAUSE ] && ! grep -q "round $n done" $C/loop.log; then
    touch $C/run/PAUSE
  fi
  if grep -q "round $n done" $C/loop.log 2>/dev/null; then
    touch $C/run/PAUSE
    log "round $n done: combining the pool"
    cd $C && timeout 14400 $PY -u build_and_cloud.py >> compose.log 2>&1
    rm -f $C/run/PAUSE
    n=$(( n + 3 ))
    while grep -q "round $n done" $C/loop.log 2>/dev/null; do n=$(( n + 3 )); done
  fi
  sleep 30
done
touch $C/run/STOP; rm -f $C/run/PAUSE
log "time limit or STOP reached: the loop stops at the next round boundary"
