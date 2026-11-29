<p align="center">
  <img src="docs/media/readme/hero_fleet.webp" width="100%" alt="IFAC 2026 코스에서 차 1536대가 동시에 달리는 화면">
</p>

<h1 align="center">TENTH</h1>

<p align="center">
  <b>1/10 크기 자율주행 레이싱을 위한 시뮬레이터이자 학습 환경.</b><br>
  게임처럼 달리고, 연구실처럼 훈련합니다.
</p>

<p align="center">
  <a href="README.md">English</a> · <b>한국어</b>
</p>

<p align="center">
  <a href="#시뮬레이터">시뮬레이터</a> ·
  <a href="#주행-구조">주행 구조</a> ·
  <a href="#학습-환경과-데이터">학습</a> ·
  <a href="#빠른-시작">빠른 시작</a>
</p>

<p align="center">
  <img alt="Linux" src="https://img.shields.io/badge/Linux-x86__64-2b2f36">
  <img alt="Godot 4.7" src="https://img.shields.io/badge/Godot-4.7-2b2f36">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-2b2f36">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-GPU-2b2f36">
</p>

---

TENTH는 [RoboRacer](https://roboracer.ai)(옛 F1TENTH) 자율주행 레이싱 시뮬레이터입니다. 같은 물리 위에 강화학습 환경도 함께 들어 있습니다.

코스, 차, 드라이버를 고르고 달립니다. 주행, 차 구성, 코스 편집을 모두 앱 안에서 합니다.
같은 시뮬레이션 코어가 GPU에서 **차 1536대를 동시에** 돌립니다. 이 저장소의 주행 정책은 그렇게 훈련됩니다.

> 위: IFAC 2026 코스에서 차 1536대가 동시에 달리는 화면입니다. 옅은 형체 하나가 차 한 대입니다.

<br>

## 한눈에 보기

- **대회 방식 그대로 달립니다.** 상자를 놓았다가 치우는 예선, 서로 반대편에서 출발하는 1대1 본선.
- **실제 대회 코스 13개.** ICRA 2022부터 IFAC 2026까지. 고치고, 새로 만들고, 내 차의 주행 기록에서 가져옵니다.
- **실제 부품이 있는 차고.** 2D LiDAR 25종, IMU 18종, 3D LiDAR 17종. 3D 포인트 클라우드를 바로 봅니다.
- **계획을 실행하는 세 가지 방식.** 이상적인 차부터 실제 제어기와 차량 동역학까지.
- **눈으로 보는 훈련.** 훈련 중인 모든 차, 진행 상황, 시험 점수. 이 PC든 원격 서버든.
- **End-to-end 드라이버.** LiDAR를 넣으면 1초 궤적과 속도 프로파일이 나옵니다.

<br>

## 시뮬레이터

<p align="center">
  <img src="docs/media/readme/main_menu.jpg" width="100%" alt="TENTH 메인 화면: 달리기, 차고, 코스, 훈련, 기록">
</p>

화면은 다섯 개입니다. **달리기**, **차고**, **코스**, **훈련**, **기록**.
앱은 Godot 4로 만들었습니다. 물리, 센서, 드라이버는 파이썬 시뮬레이션 서버가 GPU에서 돌립니다.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/readme/system_dark_ko.svg">
    <img src="docs/media/readme/system_light_ko.svg" width="100%" alt="TENTH 앱, 시뮬레이션 서버, 라이브러리, 훈련 실행">
  </picture>
</p>

<br>

### 달리기

<p align="center">
  <img src="docs/media/readme/race_1v1.webp" width="100%" alt="1대1 레이스: 학습된 정책이 상대를 따라잡는 장면">
</p>

세션 방식은 두 가지입니다. 둘 다 실제 대회 진행 방식을 따릅니다.

- **예선.** 차 한 대가 달립니다. 상자를 놓았다가 중간에 치웁니다. 점수는 연속 무충돌 바퀴 수, 그다음 최고 랩입니다.
- **1대1.** 두 차가 코스 반대편에서 출발합니다. 각자 자기 출발선에서 랩을 잽니다. 목표 바퀴 수나 제한 시간까지 달립니다.

세션을 불러오는 동안 준비 단계가 표시되고, 3·2·1을 센 뒤 출발합니다. 끝나면 결과 화면과 바퀴 기록이 나오고 리플레이로 저장됩니다.

<table>
  <tr>
    <td width="50%"><img src="docs/media/readme/drive_setup_1v1.jpg" alt="레이스 준비 화면"><br><sub>준비: 코스, 드라이버, 차, 실행 방식, 방식, 상대, 상자.</sub></td>
    <td width="50%"><img src="docs/media/readme/drive_prep.jpg" alt="세션 준비 중"><br><sub>준비 중. 세션을 불러오는 동안 지금 단계를 보여 줍니다.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/media/readme/drive_count.jpg" alt="3·2·1 출발"><br><sub>3·2·1 다음 출발. 상자가 놓인 예선입니다.</sub></td>
    <td width="50%"><img src="docs/media/readme/drive_result_1v1.jpg" alt="1대1 결과"><br><sub>5바퀴 본선의 결과.</sub></td>
  </tr>
</table>

<br>

### 코스

<p align="center">
  <img src="docs/media/readme/course_gallery.png" width="100%" alt="대회 코스 13개">
</p>

코스 13개는 모두 실제 대회의 지도에서 왔습니다.

<table>
  <tr>
    <td width="50%"><img src="docs/media/readme/courses_list.jpg" alt="코스 목록"><br><sub><b>고르기.</b> 코스를 고르고 달리기를 누릅니다.</sub></td>
    <td width="50%"><img src="docs/media/readme/course_edit.jpg" alt="코스 편집"><br><sub><b>편집.</b> 호스, 상자, 출발선, 방향을 고치고 바로 시험 주행합니다.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/media/readme/course_generate.jpg" alt="코스 생성"><br><sub><b>생성.</b> 크기, 길이, 폭, 헤어핀 수를 넣으면 새 코스가 나옵니다.</sub></td>
    <td width="50%"><img src="docs/media/readme/course_import.jpg" alt="주행 기록에서 가져오기"><br><sub><b>가져오기.</b> 실차 주행 기록이 코스가 됩니다. 차의 측정된 한계도 함께 읽습니다.</sub></td>
  </tr>
</table>

<br>

### 차고

<p align="center">
  <img src="docs/media/readme/lidar3d_cloud.webp" width="100%" alt="주행 중인 32채널 3D LiDAR의 포인트 클라우드">
</p>

실제로 가진 차를 그대로 만듭니다. 섀시, 타이어, 구동, 조향, 센서, 컴퓨터를 고릅니다.
기본 차는 Hokuyo UST-10LX를 단 Traxxas Slash 4x4입니다.

센서 목록에는 **2D LiDAR 25종, IMU 18종, 3D LiDAR 17종**이 있습니다. 값마다 출처가 표시됩니다. 규격서인지 가정인지 알 수 있습니다.
단 센서가 곧 드라이버가 보는 것입니다. 시야, 거리, 주기, 잡음이 그대로 반영됩니다.

<table>
  <tr>
    <td width="33%"><img src="docs/media/readme/garage.jpg" alt="차고"><br><sub>차고.</sub></td>
    <td width="33%"><img src="docs/media/readme/garage_lidar2d.jpg" alt="2D LiDAR 고르기"><br><sub>360° 2D LiDAR와 그 시야.</sub></td>
    <td width="33%"><img src="docs/media/readme/garage_lidar3d.jpg" alt="3D LiDAR 고르기"><br><sub>3D LiDAR와 세로 시야.</sub></td>
  </tr>
</table>

<br>

### 실행 방식

<p align="center">
  <img src="docs/media/readme/exec_modes.jpg" width="72%" alt="준비 화면. 넷째 줄이 실행 방식입니다">
</p>

드라이버는 계획을 냅니다. 그 계획이 어떻게 움직임이 되는지는 고를 수 있습니다.

| 방식 | 계획이 실행되는 방법 |
|---|---|
| **이상적** | 차가 계획을 정확히 따라갑니다. |
| **차의 응답** | 조향과 속도가 실제 구동기처럼 늦게 따라오고 한계에 걸립니다. |
| **실차 방식** | 실제 추종 제어기가 차량 동역학 위에서 계획을 따라갑니다. |

<br>

### 훈련

<p align="center">
  <img src="docs/media/readme/train_live_follow.jpg" width="100%" alt="원격 서버에서 돌고 있는 훈련에서 차 한 대를 따라가는 화면">
</p>

훈련 화면은 돌고 있는 훈련과 끝난 훈련을 읽습니다. 이 PC의 것도, 원격 서버의 것도 읽습니다.

- **실시간 화면.** 훈련 중인 모든 차를 위에서 보거나 한 대를 따라가며 봅니다.
- **진행 상황.** 훈련마다 분당 바퀴, 속도, 최고 랩, 남은 시간.
- **시험 점수.** 체크포인트마다 대회 규칙으로 채점한 점수를 기준 드라이버와 나란히 봅니다.
- **비교.** 여러 훈련을 같은 점수로 비교합니다.
- **체크포인트를 드라이버로.** 체크포인트를 등록하면 달리기에서 바로 달립니다.

훈련이 있는 곳(이 PC의 폴더나 원격 서버)은 `~/.config/tenth/training.yaml`에 적습니다. 형식은 `library/training.example.yaml`에 있습니다.

새 훈련은 앱이 명령을 만들어 줍니다. 앱에서 바로 시작하는 기능은 예정입니다.

<p align="center">
  <img src="docs/media/readme/train_scores.jpg" width="72%" alt="체크포인트별 시험 점수를 기준 드라이버와 비교한 그래프. 아래는 그 훈련의 차들을 실시간으로 본 화면">
</p>

<br>

### 드라이버

<p align="center">
  <img src="docs/media/readme/real_vs_sim.png" width="100%" alt="실제 대회 날 주행 기록과, 같은 스택이 TENTH에서 달린 경로">
</p>

| 드라이버 | 설명 |
|---|---|
| **학습된 정책** | 아래에서 소개하는 end-to-end 드라이버. |
| **Follow-the-Gap** | 널리 쓰이는 반응형 기준 드라이버. |
| **HYU_WS** | 실차용 레이스 스택 전체를 드라이버로 옮긴 것. |

HYU_WS는 실제 차에서 대회를 뛴 스택입니다. 그림 위쪽은 IFAC 2026 코스의 대회 날 주행 기록입니다. 아래쪽은 같은 스택이 TENTH에서 같은 상자 배치로 달린 경로입니다.

<br>

## 주행 구조

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/readme/e2e_dark_ko.svg">
    <img src="docs/media/readme/e2e_light_ko.svg" width="100%" alt="LiDAR와 IMU가 정책으로 들어가고, 1초 계획이 나오고, 제어기와 차로 이어지는 구조">
  </picture>
</p>

정책은 최근 LiDAR 스캔 몇 장과 IMU를 읽습니다. 지도, 위치 추정, 카메라는 쓰지 않습니다.

출력은 조향 명령이 아니라 **계획**입니다. 앞으로 1초를 덮는 점 10개이고, 점마다 속도가 붙습니다.
제어기가 이 계획을 따라갑니다. 정책은 0.1초마다 다시 계획합니다.

작은 순환 기억이 있어서 방금 지나온 것을 기억합니다.

<br>

## 학습 환경과 데이터

<p align="center">
  <img src="docs/media/readme/train_follow.webp" width="100%" alt="한 코스를 함께 달리는 차 1536대. 따라가는 차 주변에 나머지 차를 옅은 형체로 그립니다">
</p>

- **GPU에서 한꺼번에.** 차 1536대의 물리, LiDAR, 접촉을 PyTorch로 함께 계산합니다.
- **실차에서 온 물리.** 속도 응답과 LiDAR 잡음·누락은 대회 날 주행 기록에 맞췄습니다. 조향 응답은 실차 주행 기록에서 식별했습니다.
- **처음부터 강화학습으로 훈련.** 코스 하나로도, 여러 코스로도 훈련합니다.
- **대회처럼 시험.** 체크포인트마다 상자를 놓았다가 치우는 예선 세션을 달립니다. 연속 무충돌 바퀴 수와 최고 랩으로 채점합니다.

<br>

## 빠른 시작

**필요한 것**

- Linux x86_64
- Python 3.10 이상
- NVIDIA GPU 권장. CPU에서는 실시간의 약 0.4배로 돕니다.
- `git`, `curl`, `unzip`
- Godot은 미리 설치하지 않아도 됩니다. 빌드 스크립트가 Godot 4.7.2를 받아 해시를 확인합니다.

**앱 설치.** 이 저장소를 받은 폴더에서 실행합니다.

```bash
./setup.sh                           # 가상 환경, PyTorch, 시뮬레이터 패키지
packaging/tenth/build.sh             # 커밋된 HEAD로 game/build/dist/TENTH/ 를 만듦

mkdir -p ~/Applications
cp -r game/build/dist/TENTH ~/Applications/
~/Applications/TENTH/install.sh --python "$PWD/.venv/bin/python" --gpu 0
```

첫 빌드에서 Godot과 내보내기 템플릿을 받습니다. 약 1.3 GB입니다.

**실행**

```bash
~/Applications/TENTH/tenth-launch          # 또는 앱 메뉴의 TENTH 아이콘
~/Applications/TENTH/tenth-launch check    # 서버만 띄워 무엇을 쓰는지 출력하고 끝냄
```

설정은 `~/.config/tenth/config.yaml` 한 곳에 있습니다.

**설치 없이 저장소에서 바로 실행**

```bash
.venv/bin/python game/tools/tenth.py run
```

**새로 받은 저장소에서**

- **Follow-the-Gap은 바로 달립니다.** 코스 13개의 지도는 모두 저장소에 들어 있습니다.
- **학습된 드라이버는 체크포인트 파일이 있어야 합니다.** 이 파일은 저장소에 없습니다. 없으면 준비 화면에 체크포인트가 없다고 표시됩니다.
- **상자.** 코스의 저장된 상자 배치가 이 PC에 없으면 무작위로 놓고, 준비 화면에 그렇게 알립니다.

<br>

## 저장소 구성

```
game/          TENTH 앱(Godot 4): 화면과 3D
f1sim/         시뮬레이션 코어, 서버, 학습 환경과 훈련(Python, PyTorch)
library/       코스, 차, 센서 부품, 드라이버, 규칙(YAML)
packaging/     앱 빌드·설치 스크립트
f1sim_ros/     시뮬레이터의 ROS 2 브리지
docs/          문서
```

<br>

## 만든 사람들

TENTH는 RoboRacer 대회에 나가는 팀이 만듭니다. 차를 트랙에 올리기 전에 준비하는 데 씁니다.
