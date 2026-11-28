#!/bin/bash
cd /home/shchon11/F1tenth_E2E/docs/pm/app-drive-diag-2026-11-29/scripts
while ! grep -q "CHAIN DONE" /data/pm-app-drive-diag-2026-11-29/chain1.log; do sleep 30; done
./chain.sh list_smoke.txt
./chain.sh list2.txt
