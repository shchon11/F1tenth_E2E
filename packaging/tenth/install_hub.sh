#!/usr/bin/env bash
# 훈련 허브(f1sim/server/hub.py)를 이 PC의 systemd 사용자 서비스 tenth-hub.service로 설치하고 다시 띄운다(부팅 뒤 로그인과 함께 뜸).
# 허브 PC에서만 돈다(허브 PC = ~/.config/tenth/hub.yaml이 있는 PC). 설치본에는 install-hub.sh 이름으로 들어가고, 허브 PC에서는
# install_local.sh가 설치 끝에 불러 새 코드로 다시 띄운다.
#   install-hub.sh          설정(없으면 만듦: 이 PC의 Tailscale 주소) -> 유닛 -> 다시 띄움 -> /v1/health 확인
#   install-hub.sh --url    설정의 주소만 출력(http://<bind>:<port>; 설정이 없으면 빈 줄). 다른 PC 설치가 기본 주소로 쓴다
# 설정 ~/.config/tenth/hub.yaml: bind(Tailscale 주소만 받음), port, period_s(모으는 주기), name(이 PC 실행 묶음 이름).
# 허브 PC를 옮기려면: 새 PC에서 이것을 돌리고(주소는 그 PC의 Tailscale 주소로 저절로), 다른 PC의 ~/.config/tenth/config.yaml
# training_hub 한 줄의 주소만 바꾼다. 코드 = 설치본(<설치본>/server), 파이썬·자료 = config.yaml의 python·library·data.
set -euo pipefail
APP="${TENTH_APP:-$HOME/Applications/TENTH}"
HCFG="$HOME/.config/tenth/hub.yaml"
CFG="$HOME/.config/tenth/config.yaml"
val() { sed -n "s/^$1:[[:space:]]*//p" "$2" 2>/dev/null | head -1 | cut -d'#' -f1 | sed 's/[[:space:]]*$//; s/^"//; s/"$//'; }
url() {
  [ -f "$HCFG" ] || { echo ""; return; }
  local b p
  b="$(val bind "$HCFG")"; p="$(val port "$HCFG")"
  case "$b" in *:*) b="[$b]" ;; esac
  echo "http://$b:${p:-47900}"
}
if [ "${1:-}" = "--url" ]; then url; exit 0; fi

if [ ! -f "$HCFG" ]; then
  TSIP="$(tailscale ip -4 2>/dev/null | head -1 || true)"
  [ -n "$TSIP" ] || { echo "Tailscale 주소를 찾지 못했습니다(tailscale ip -4). 허브는 Tailscale 주소에만 묶습니다." >&2; exit 1; }
  mkdir -p "$(dirname "$HCFG")"
  cat > "$HCFG" <<EOF
schema: tenth.hub/1
# 훈련 허브 설정(이 PC = 허브 PC). install-hub.sh가 없을 때만 쓴다. 다른 PC는 config.yaml의 training_hub 한 줄로 이 허브를 읽는다.
bind: $TSIP          # 이 PC의 Tailscale 주소(tailscale ip -4). Tailscale 주소만 받음
port: 47900
period_s: 30           # 모으는 주기 [s]
name: ""               # 이 PC 실행 묶음의 이름(비우면 호스트 이름)
EOF
  echo "허브 설정 씀: $HCFG"
fi
PY="$(val python "$CFG")"; LIBD="$(val library "$CFG")"; DATA="$(val data "$CFG")"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "config.yaml의 python이 없습니다: ${PY:-(비어 있음)} ($CFG)" >&2; exit 1; }
[ -f "$APP/server/tenth_boot.py" ] || { echo "설치본 서버가 없습니다: $APP/server (먼저 설치)" >&2; exit 1; }
UNIT="$HOME/.config/systemd/user/tenth-hub.service"
mkdir -p "$(dirname "$UNIT")"
cat > "$UNIT" <<EOF
[Unit]
Description=TENTH 훈련 허브 (학습 상태·결과를 Tailscale 주소에서 읽기 전용으로; 설정 $HCFG)
After=network-online.target

[Service]
Environment=PYTHONPATH=$APP/server
Environment=TENTH_LIBRARY=${LIBD:-$APP/library}
Environment=TENTH_DATA=${DATA:-$APP/data}
Environment=OMP_NUM_THREADS=1
Environment=PYTHONUNBUFFERED=1
ExecStart=$PY -m tenth_boot f1sim.server.hub
Restart=always
RestartSec=15
MemoryMax=1G
MemorySwapMax=0
Nice=5

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable tenth-hub.service >/dev/null 2>&1
systemctl --user restart tenth-hub.service
U="$(url)"
for _ in $(seq 1 40); do
  if curl -fsS -m 3 "$U/v1/health" >/dev/null 2>&1; then echo "훈련 허브: $U (tenth-hub.service, 설정 $HCFG)"; exit 0; fi
  sleep 1
done
echo "훈련 허브가 40 s 안에 답하지 않습니다($U): journalctl --user -u tenth-hub -n 50" >&2
exit 1
