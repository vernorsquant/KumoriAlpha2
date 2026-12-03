#!/bin/bash
# After the two seed rounds: combine the pool and check it on the mining and validation windows.
# The cloud run is started by hand afterwards, so nothing reaches the final test window unattended.
C=/root/workspace/KumoriAlpha2/campaigns/kappa-ford
until grep -q "round 2 started" $C/loop.log 2>/dev/null; do sleep 20; done
touch $C/run/PAUSE
until grep -q "round 2 done" $C/loop.log 2>/dev/null; do sleep 30; done
cd $C && /root/workspace/KumoriAlpha2/.venv/bin/python -u build_only.py >> compose.log 2>&1
echo "[$(date +%T)] build after seed rounds finished (rc=$?); loop stays paused" >> compose.log
