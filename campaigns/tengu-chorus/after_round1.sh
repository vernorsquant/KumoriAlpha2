#!/bin/bash
# After round 1 (seed round): combine the pool, validate, cloud run if it qualifies, then let the loop continue.
C=/root/workspace/KumoriAlpha2/campaigns/tengu-chorus
touch $C/run/PAUSE
until grep -q "round 1 done" $C/loop.log; do sleep 30; done
cd $C && /root/workspace/KumoriAlpha2/.venv/bin/python -u campaign.py compose >> compose.log 2>&1
echo "[$(date +%T)] compose after round 1 finished (rc=$?)" >> compose.log
rm -f $C/run/PAUSE
