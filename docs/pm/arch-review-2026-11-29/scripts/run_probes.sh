#!/bin/bash
# 구조 심사(2026-11-29) GPU 작업 사슬: 4070 한 번에 하나, RAM 4 GB 상한, 시작 전 available >= 4 GB. 학습 없음(진단용 지도학습만).
D=/data/pm-arch-review-2026-11-29
S=/home/shchon11/F1tenth_E2E/docs/pm/arch-review-2026-11-29/scripts
PY=/home/shchon11/F1tenth_E2E/.venv/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$D/src/f1sim
mkdir -p $D/probe
job() {  # tag cmd...
  local TAG=$1; shift
  [ -e $D/probe/$TAG.done ] && { echo "$(date +%T) skip $TAG"; return; }
  local AV=$(free -g | awk '/Mem:/{print $7}')
  if [ "$AV" -lt 4 ]; then echo "$(date +%T) RAM available ${AV} GB < 4: stop"; exit 1; fi
  echo "$(date +%T) start $TAG"
  systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 timeout 3600 $PY -u "$@" > $D/probe/$TAG.log 2>&1
  local rc=$?
  echo "$(date +%T) end $TAG rc $rc"
  [ $rc -eq 0 ] && touch $D/probe/$TAG.done
}
EP=${EP:-8}
for M in ${SOLO:-frozen_lin frozen_mlp frozen_mem same deep tf bev}; do
  job solo_${M}_n3 $S/probe_run.py solo $M 3 $EP solo_${M}_n3
done
for MN in ${RACE:-frozen_mlp:3 frozen_mem:3 frozen_hs:3 same:3 deep:1 deep:3 deep:5 deep:10 bev:1 bev:3 bev:10 tf:3}; do
  M=${MN%%:*}; N=${MN##*:}
  job race_${M}_n${N} $S/probe_run.py race $M $N $EP race_${M}_n${N}
done
echo "$(date +%T) probes done"; touch $D/probe/all.done
