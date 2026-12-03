#!/bin/bash
cd /root/workspace/KumoriAlpha2
exec .venv/bin/python campaign_v1parity.py loop >> runs/v1parity_loop.log 2>&1
