#!/bin/bash
# chain1 이 끝나면 다음 목록을 돈다
while ! grep -q "CHAIN DONE" /data/pm-app-drive-diag-2026-11-29/chain1.log; do sleep 30; done
exec ./chain.sh "$1"
