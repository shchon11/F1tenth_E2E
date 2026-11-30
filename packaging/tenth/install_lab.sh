#!/usr/bin/env bash
# 연구실 PC 설치·갱신(다시 돌리면 바뀐 것만 보냄). 먼저 packaging/tenth/build.sh.
#   - 설치본: game/build/dist/TENTH -> lab:~/Applications/TENTH (앱이 열려 있으면 멈춤)
#   - 서버 자료: lab_manifest.py 목록(체크포인트·상자 배치·지도·캐시) -> lab:~/F1tenth/tenth/ (서버의 HOME으로 씀)
#     기존 ~/F1tenth/console_main, ~/F1tenth/F1tenth_E2E, ~/f1sim_runs, ~/.cache/f1sim 은 건드리지 않는다.
#   - 서버 파이썬: 그 PC의 ~/F1tenth/.venv(torch 2.10), GPU 0(4060 Ti), 메모리 상한 10G
# 터널은 6~9 MB/s, ssh를 한꺼번에 12개 넘게 열면 끊긴다 -> rsync 한 줄씩, 끊기면 이어받기(--partial)로 3번까지.
# 다른 PC(12-01, update.sh <이름>|all): LAB_NAME·LAB_H(ssh 대상)·LAB_PY(그 PC의 서버 파이썬)·LAB_MEM(서버 메모리 상한)·LAB_GPU,
# LAB_PCFG=0이면 연구실 PC 전용 훈련 원격 설정(hops: ACE)을 쓰지 않는다. 값은 사용자 설정 ~/.config/tenth/hosts에서(update.sh).
# 연구실 PC도 그 파일의 "lab" 줄(ssh 대상·서버 파이썬·메모리 상한)에서 온다. 주소·계정은 저장소에 두지 않는다.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
DIST="$REPO/game/build/dist/TENTH"
H="${LAB_H:?LAB_H(ssh 대상)가 없습니다: ~/.config/tenth/hosts의 lab 줄을 쓰는 update.sh lab 으로 부르십시오}"
NAME="${LAB_NAME:-lab}"; RPY="${LAB_PY:-~/F1tenth/.venv/bin/python}"; RMEM="${LAB_MEM:-10G}"; RGPU="${LAB_GPU:-0}"
PCFG="${LAB_PCFG:-1}"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15"
[ -x "$DIST/tenth.x86_64" ] || { echo "빌드가 없습니다: $DIST (packaging/tenth/build.sh 먼저)" >&2; exit 1; }
say() { echo "[$NAME $(date +%T)] $*"; }
retry() { for t in 1 2 3; do "$@" && return 0; say "실패($t번째) -> 다시"; sleep 3; done; return 1; }

say "연구실 PC 확인"
$SSH "$H" 'mkdir -p ~/Applications/TENTH/run ~/F1tenth/tenth/data && flock -n ~/Applications/TENTH/run/launcher.lock true' \
  || { echo "연구실 PC의 TENTH가 실행 중입니다(또는 접속 실패). 닫고 다시 돌리십시오." >&2; exit 1; }

# 훈련 화면의 접근 경로: 연구실 PC의 예전 설치본 library/training.yaml -> 그 PC의 ~/.config/tenth/training.yaml(설치본을 바꾸기 전에;
# 그 PC의 원격 덮어쓰기 hops: ["ACE"]는 그대로 이김)
say "훈련 설정 옮기기(연구실 PC)"
$SSH "$H" 'f=~/Applications/TENTH/library/training.yaml; [ -f "$f" ] && '"$RPY"' - "$f" ~/.config/tenth/training.yaml || true' \
  < "$HERE/migrate_training.py"

say "설치본 보내기($(du -sh "$DIST" | cut -f1))"
# library 안의 사용자 파일(훈련 탭에서 등록한 드라이버·만든 코스·지도·차)은 --delete가 지우지 않게 지킨다(11-30: 연구실 PC의
# drivers_user가 갱신마다 지워졌음). 자동 갱신(tenth-launch)은 MANIFEST.json으로 같은 것을 가려 옮긴다
KEEP=(--exclude /logs/ --exclude /run/ --exclude /data/ --filter "P /library/drivers_user/" --filter "P /library/courses_user/"
      --filter "P /library/course_maps_user/" --filter "P /library/cars/*.car.yaml")
retry rsync -a --delete --partial "${KEEP[@]}" -e "$SSH" "$DIST/" "$H:Applications/TENTH/"

say "서버 자료 목록 만들기"
STAGE="$REPO/game/build/lab_data"
rm -rf "$STAGE"; mkdir -p "$STAGE"
"$REPO/.venv/bin/python" "$HERE/lab_manifest.py" "$DIST" | while IFS=$'\t' read -r src dst; do
  mkdir -p "$STAGE/$(dirname "$dst")"
  ln -s "$src" "$STAGE/$dst"
done
say "서버 자료 보내기($(du -shL "$STAGE" | cut -f1)) -> ~/F1tenth/tenth/"
retry rsync -a -L --partial -e "$SSH" "$STAGE/" "$H:F1tenth/tenth/"

# 훈련 탭의 허브 주소(그 PC config.yaml의 training_hub, 없을 때만): TENTH_HUB_URL 또는 이 PC(허브 PC)의 허브 설정 주소
HUB_URL="${TENTH_HUB_URL:-$(bash "$HERE/install_hub.sh" --url)}"
say "연구실 PC에서 설정·앱 메뉴·바탕화면 아이콘${HUB_URL:+ (훈련 허브 $HUB_URL)}"
$SSH "$H" 'bash ~/Applications/TENTH/install.sh --python '"$RPY"' --gpu '"$RGPU"' --device cuda \
  --data ~/F1tenth/tenth/data --external ~/F1tenth/tenth/external --server-home ~/F1tenth/tenth \
  --server-mem '"$RMEM"' --min-free 4 --bank-root "$HOME/F1tenth/tenth/banks"'"${HUB_URL:+ --hub $HUB_URL}"

# 훈련 화면의 원격: 이 PC의 ACE 경유(<연구실 PC> -> ACE)는 이 PC 기준이다. 연구실 PC에서는
# 첫 칸이 자기 자신(연구실 PC의 터널 주소)이라 바로 `ssh ACE`. 진짜 홈의 ~/.config/tenth/training.yaml이
# 공용 설정을 덮어쓴다(서버가 HOME을 server_home으로 바꿔 돌아도 진짜 홈에서 읽음). 이미 있으면 건드리지 않는다.
[ "$PCFG" = 1 ] || { say "끝"; exit 0; }
say "연구실 PC의 훈련 원격 설정(~/.config/tenth/training.yaml)"
$SSH "$H" 'f="$HOME/.config/tenth/training.yaml"; if [ -f "$f" ]; then echo "그대로 둠: $f"; else
  mkdir -p "$(dirname "$f")"; cat > "$f.tmp" && mv "$f.tmp" "$f" && echo "씀: $f"; fi' <<'EOF'
schema: tenth.training.pc/1
# 이 PC(연구실 PC)만의 훈련 화면 설정. library/training.yaml 위에 덮어쓴다: remote는 이름이 같은 항목의 준 키만 바꾸고,
# 다른 최상위 키(local 등)는 통째로 바꾼다. packaging/tenth/install_lab.sh가 없을 때만 쓴다.
remote:
  - name: ACE
    hops: ["ACE"]          # 연구실 PC에서는 ~/.ssh/config의 ACE 별칭으로 바로
EOF
say "끝"
