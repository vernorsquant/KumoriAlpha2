#!/bin/bash
cd "$(dirname "$0")"
exec /root/workspace/KumoriAlpha2/.venv/bin/python -u campaign.py loop --rounds 10 >> loop.log 2>&1
