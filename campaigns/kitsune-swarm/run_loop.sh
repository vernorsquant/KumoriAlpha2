#!/bin/bash
cd "$(dirname "$0")"
exec /root/workspace/KumoriAlpha2/.venv/bin/python campaign.py loop >> loop.log 2>&1
