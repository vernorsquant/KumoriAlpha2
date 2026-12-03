#!/bin/bash
# Waits for the kappa-ford loop to finish its last round (run/STOP is set), then runs both diagnostics.
cd /root/workspace/KumoriAlpha2/campaigns/kappa-ford/diag
while systemctl is-active -q kumori2-kappa-ford-b || systemctl is-active -q kumori2-kappa-ford; do sleep 20; done
echo "[$(date +%T)] loop has exited; starting diagnostics" >> runner.txt
PY=/root/workspace/KumoriAlpha2/.venv/bin/python
$PY -u diag.py val > val.out 2>&1 &
sleep 45
$PY -u diag.py is > is.out 2>&1 &
wait
echo "[$(date +%T)] both diagnostics finished" >> runner.txt
