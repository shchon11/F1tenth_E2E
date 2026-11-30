#!/usr/bin/env bash
# 이 PC에 설치: game/build/dist/TENTH -> ~/Applications/TENTH (앱이 열려 있으면 멈춤), 설정·앱 메뉴·바탕화면 아이콘.
# 서버는 저장소 venv(.venv), GPU 1 = 5060(이 PC는 번호가 거꾸로: 0 = 4070), 체크포인트·캐시는 보통 홈(~/f1sim_runs, ~/.cache/f1sim),
# 결과는 /data/tenth, 메모리 상한 3G(다른 작업과 함께 돌므로).
# 훈련 허브: 이 PC가 허브 PC면(~/.config/tenth/hub.yaml) 설치 끝에 허브를 새 코드로 다시 띄운다. 훈련 탭의 허브 주소(config.yaml
# training_hub)는 없을 때만 더한다: TENTH_HUB_URL 또는 이 PC의 허브 설정 주소.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
DIST="$REPO/game/build/dist/TENTH"
APP="$HOME/Applications/TENTH"
[ -x "$DIST/tenth.x86_64" ] || { echo "빌드가 없습니다: $DIST (packaging/tenth/build.sh 먼저)" >&2; exit 1; }
mkdir -p "$APP/run"
# 훈련 화면의 접근 경로(원격·실행 폴더)를 예전 설치본의 library/training.yaml에서 사용자 설정으로 옮긴다(설치본을 바꾸기 전에)
if [ -f "$APP/library/training.yaml" ]; then
  "$REPO/.venv/bin/python" "$HERE/migrate_training.py" "$APP/library/training.yaml" "$HOME/.config/tenth/training.yaml"
fi
# 실행기가 쥔 잠금을 잡은 채로 바꾼다: 앱이 열려 있으면 바로 실패
# library 안의 사용자 파일(훈련 탭에서 등록한 드라이버·만든 코스·지도·차)은 --delete가 지우지 않게 지킨다(11-30: 연구실 PC의
# drivers_user가 갱신마다 지워졌음). 자동 갱신(tenth-launch)은 MANIFEST.json으로 같은 것을 가려 옮긴다
KEEP=(--exclude /logs/ --exclude /run/ --exclude /data/ --filter "P /library/drivers_user/" --filter "P /library/courses_user/"
      --filter "P /library/course_maps_user/" --filter "P /library/cars/*.car.yaml")
# (12-01) 앱이 열려 있으면 지금 바꾸지 않고 넘어간다(실패 아님): 이 PC도 켤 때 허브에서 새 판을 받는다(자동 갱신, 허브는
# publish.py가 방금 올린 판). update.sh all이 여기서 멈추지 않고 연구실 PC·다른 PC로 이어 간다
if ! flock -n "$APP/run/launcher.lock" rsync -a --delete "${KEEP[@]}" "$DIST/" "$APP/"; then
  echo "[install] 이 PC의 TENTH가 열려 있어 지금 바꾸지 않음 -> 다음에 켤 때 허브에서 받음(자동 갱신)"
  exit 0
fi
HUB_URL="${TENTH_HUB_URL:-$(bash "$HERE/install_hub.sh" --url)}"
"$APP/install.sh" --python "$REPO/.venv/bin/python" --gpu 1 --device cuda --data /data/tenth --external "$REPO/external" \
  --server-mem 3G --app-mem 3G --min-free 3 ${HUB_URL:+--hub "$HUB_URL"}
if [ -f "$HOME/.config/tenth/hub.yaml" ]; then
  bash "$APP/install-hub.sh"
fi
