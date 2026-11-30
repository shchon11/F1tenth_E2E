#!/usr/bin/env bash
# 한 줄 갱신: 다시 빌드하고, 훈련 허브에 배포하고, 설치한다.
#   packaging/tenth/update.sh [local|lab|both|all|<이름>|publish] [--worktree]   # 기본 both. --worktree = 커밋 안 한 변경까지 넣음(시험용)
#   all = 이 PC + 연구실 PC + 사용자 설정 ~/.config/tenth/hosts의 PC 전부, <이름> = 그 파일의 PC 하나, publish = 빌드 + 배포만.
#   hosts 한 줄 = "<이름> <ssh 대상> <그 PC의 서버 파이썬> <서버 메모리 상한>" (# 주석). 주소·계정은 저장소에 두지 않는다.
# 배포(publish.py): 이 PC가 허브 PC면 빌드마다 허브의 최신 판이 바뀐다. 다른 PC의 tenth-launch는 시작할 때 허브에서 그 판을 받는다
# (자동 갱신). 그래서 다른 PC가 꺼져 있거나 앱이 열려 있어 지금 못 보내도, 그 PC는 다음에 열 때 최신 판이 된다.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
HOSTS="${TENTH_HOSTS:-$HOME/.config/tenth/hosts}"
TARGET="both"; WT=""
for a in "$@"; do
  case "$a" in
    --worktree) WT="--worktree" ;;
    -*) echo "사용법: update.sh [local|lab|both|all|<이름>|publish] [--worktree]" >&2; exit 2 ;;
    *) TARGET="$a" ;;
  esac
done
host_line() { [ -f "$HOSTS" ] && sed 's/#.*//' "$HOSTS" | awk -v n="$1" 'NF >= 2 && $1 == n' | head -1; }
install_host() {   # <이름> <ssh 대상> [파이썬] [메모리]
  LAB_NAME="$1" LAB_H="$2" LAB_PY="${3:-~/F1tenth/.venv/bin/python}" LAB_MEM="${4:-8G}" LAB_PCFG=0 bash "$HERE/install_lab.sh"
}
# 다른 PC에 지금 못 보냄(앱이 열려 있음·꺼져 있음): 멈추지 않고 다음 PC로. 그 PC는 다음 실행 때 허브에서 받는다
remote() {   # <이름> <명령...>
  local n="$1"; shift
  "$@" || echo "[update] $n: 지금 보내지 못함 -> 그 PC가 다음에 TENTH를 열 때 허브에서 받음"
}
case "$TARGET" in
  local|lab|both|all|publish) ;;
  *) [ -n "$(host_line "$TARGET")" ] || { echo "모르는 대상 $TARGET ($HOSTS에 없음)" >&2; exit 2; } ;;
esac
bash "$HERE/build.sh" $WT
"$REPO/.venv/bin/python" "$HERE/publish.py"
case "$TARGET" in
  publish) ;;
  local) bash "$HERE/install_local.sh" ;;
  lab)   bash "$HERE/install_lab.sh" ;;
  both)  bash "$HERE/install_local.sh"; remote lab bash "$HERE/install_lab.sh" ;;
  all)   bash "$HERE/install_local.sh"; remote lab bash "$HERE/install_lab.sh"
         if [ -f "$HOSTS" ]; then
           sed 's/#.*//' "$HOSTS" | awk 'NF >= 2' | while read -r n h py mem; do remote "$n" install_host "$n" "$h" "$py" "$mem" < /dev/null; done
         fi ;;
  *)     read -r n h py mem <<< "$(host_line "$TARGET")"; install_host "$n" "$h" "$py" "$mem" ;;
esac
