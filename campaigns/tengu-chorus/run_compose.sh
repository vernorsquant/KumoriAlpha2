#!/bin/bash
cd "$(dirname "$0")"
exec /root/workspace/KumoriAlpha2/.venv/bin/python -u campaign.py compose >> compose.log 2>&1
