## 화면 문구 한 곳. 화면 스크립트는 글자를 직접 쓰지 않고 여기 상수를 읽는다.
## 절(## 머리)은 문구 표(docs/pm/sim-copy-2026-11-30/COPY.md)의 화면 칸과 같고, 표의 '키' 칸 = 여기 상수 이름이다(1:1).
## 여러 화면에 나오는 말은 '공통' 상수가 있고, 화면 절의 상수가 그것을 가리킨다(= 공통). 한 화면만 바꾸려면 그 화면 상수에
## 글자를 직접 쓰면 된다. 서버·자료가 보내는 이름(실행 방식, 준비 단계, 규칙 이름, 차고 항목)은 서버 쪽이 한 곳이다
## (f1sim/f1sim/server/library.py · stages.py · cars.py, library/rules/*.yaml). 실행기(tenth_launch.py) 문구는 그 파일 위쪽.
class_name Copy
extends RefCounted

# ---- 공통(여러 화면) ----
const LOADING := "불러오는 중"
const RECEIVING := "받는 중"
const MAKING := "만드는 중"
const SAVING := "저장 중"
const CONNECTING := "연결 중"
const RETRY := "다시 시도"
const CANCEL := "취소"
const CONFIRM_DELETE := "정말 삭제"
const LEAVE_UNSAVED := "저장 안 하고 나가기"
const REPLAY := "리플레이"
const LAP := "랩"
const LAPS_N := "%d랩"
const SECONDS_N := "%d초"
const BEST_LAP := "베스트 랩"
const CUR_LAP := "현재 랩"
const CLEAN_STREAK := "연속 클린 랩"
const OBSTACLE := "장애물"
const OBSTACLE_REMOVE := "장애물 제거"
const NO_REMOVE := "제거 안 함"
const MAP := "맵"
const DRIVE := "주행"
const BACK := "뒤로"
const SAVE := "저장"
const DELETE := "삭제"
const DUPLICATE := "복제"
const ON := "켬"
const OFF := "끔"
const NONE := "없음"
const NO_REPLY := "응답 없음"
const SERVER_NO_REPLY := "서버 응답 없음"
const COURSE := "코스"
const DRIVER := "드라이버"
const CAR := "차"
const OPPONENT := "상대"
const OPP_CAR := "상대 차"
const CONTACT := "접촉"
const STEER := "조향"
const SETTINGS := "설정"
const EXEC := "주행 조건"          # 실행 방식 줄(주행 준비 · 결과). 값 이름은 서버 library.py execs
const MODE := "모드"

# ---- 메인 ----
const MAIN_DRIVE := DRIVE
const MAIN_GARAGE := "차고"
const MAIN_COURSES := COURSE
const MAIN_TRAINING := "훈련"
const MAIN_RECORDS := "기록"
const MAIN_SETTINGS := SETTINGS
const MAIN_QUIT := "종료"

# ---- 주행 준비 ----
const SETUP_TITLE := DRIVE
const SETUP_EXEC := EXEC
const SETUP_MODE := MODE
const SETUP_H2H := "1대1"                  # 규칙 형식 head_to_head의 모드 값
const SETUP_LAPS := "랩 수"
const SETUP_LAPS_N := LAPS_N
const SETUP_DURATION := "주행 시간"
const SETUP_LAYOUT := OBSTACLE
const SETUP_REMOVE := OBSTACLE_REMOVE
const SETUP_NO_REMOVE := NO_REMOVE
const SETUP_BLOCKED := " · 통과 불가"
const SETUP_RANDOM := "무작위 #%d"
const SETUP_NO_BANK := " · 저장된 배치 없음"
const SETUP_SENSOR_DIFF := " · 센서 불일치"
const SETUP_3D := " · 3D 단면"
const SETUP_NO_CKPT := " · 체크포인트 없음"
const SETUP_PAIR_NO := " · 조합 불가"
const SETUP_OPP_DRIVER := "상대 드라이버"
const SETUP_OPP_CAR := OPP_CAR
const SETUP_GO := "출발"
const SETUP_GO_ANYWAY := "그래도 출발"

# ---- 주행 준비 · 장애물 놓기(12-01) ----
const SETUP_EDITED := " · 수정"            # 장애물 줄 값 뒤: 고른 배치를 이 화면에서 고침(저장 전)
const SETUP_EDITED_NAME := "%s 수정"        # 저장 안 하고 출발한 판의 기록에 남는 배치 이름
const PLACE_SIZE := "크기"
const PLACE_SAVE_NEW := "새 배치로 저장"
const PLACE_OVERWRITE := "덮어쓰기"
const PLACE_NONE := "직접 놓음"            # 없음에서 놓기 시작한 배치의 이름 바탕
const BOX_WHY := {"wall": "벽과 겹침", "box": "장애물끼리 겹침", "start": "출발 자리", "gap": "통로 좁음"}

# ---- 준비·로딩·실패 ---- (단계 이름은 서버 stages.py)
const PREP_CLOCK := "준비"
const PREP_CANCEL := CANCEL
const PREP_RETRY := RETRY
const PREP_WHY := "원인"
const PREP_FILE := "파일"
const PREP_LOAD_FAIL := "불러오기 실패"
const PREP_MAKE_FAIL := "만들기 실패"
const PREP_NO_REPLY := SERVER_NO_REPLY
const LINK_TCP_FAIL := "TCP 연결을 시작하지 못했습니다 (%s)"
const LINK_WS_FAIL := "WebSocket 연결을 시작하지 못했습니다 (%s)"
const LINK_UNKNOWN := "알 수 없는 전송 방식: %s"
const LINK_LOST := "서버와 연결이 끊겼습니다"
const LINK_WS_CLOSED := "WebSocket이 닫혔습니다 (%d)"
const LINK_SCHEMA := "스키마 버전이 다릅니다: 서버 %s, 앱 %d"
const BAG_STEP_READ := "불러오기"
const BAG_STEP_CAR := "차 파라미터"
const BAG_STEP_TIRES := "타이어"
const BAG_STEP_LIDAR := "LiDAR"
const BAG_STEP_MAP := MAP
const BAG_STEP_WRITE := "마무리"

# ---- 주행 HUD ----
const HUD_STREAK := CLEAN_STREAK
const HUD_BEST := BEST_LAP
const HUD_CUR := CUR_LAP
const HUD_NOW_STREAK := "현재 연속"
const HUD_TIME_LEFT := "남은 시간"
const HUD_REMOVE := OBSTACLE_REMOVE
const HUD_H2H_LAPS := LAP
const HUD_H2H_CUR := CUR_LAP
const HUD_H2H_LAST := "지난 랩"
const HUD_H2H_BEST := "베스트"
const HUD_END := "세션 종료"
const HUD_ME := "내 차"
const HUD_OPP := OPPONENT
const HUD_STEER := STEER
const HUD_ACCEL := "가감속"
const HUD_GAP := "간격"
const HUD_DRAW := "무승부"
const HUD_WINNER := "승자  %s"
const HUD_CONTACTS_N := "접촉 %d"
const HUD_SPEED_X := "배속"
const PAUSE_RESUME := "계속"
const PAUSE_RETRY := "재시도"
const PAUSE_LAYERS := "화면 표시"
const PAUSE_SETTINGS := SETTINGS
const PAUSE_EXIT := "나가기"
const LAYER_MINIMAP := "미니맵"
const LAYER_LIDAR := "LiDAR"
const LAYER_PLAN := "드라이버 궤적"
const LAYER_GAUGE := "조향·가감속"
const LAYER_LAPS := "랩 기록"
const LAYER_BEV := "탑 뷰 방향"
const BEV_MAP := "맵 고정"
const BEV_CAR := "차 기준"
const HUD_COUNTDOWN := "카운트다운"

# ---- 결과 ----
const RESULT_TITLE := "결과"
const RESULT_STREAK := CLEAN_STREAK
const RESULT_STREAK_UNIT := LAP
const RESULT_BEST := BEST_LAP
const RESULT_BEST_UNIT := "초"
const RESULT_LAPS_DONE := LAP              # 1대1: 큰 칸 '랩'(달린 랩 수)
const RESULT_DIFF := "차이"
const RESULT_RETRY := "재시도"
const RESULT_LAPS := "랩 기록"
const RESULT_REPLAY := REPLAY
const RESULT_EXIT := "나가기"
const RESULT_EXEC := EXEC
const RESULT_HARD_ONLY := "강한 접촉 기준"
const RESULT_LAPS_N := LAPS_N
const RESULT_FAULT := "과실"
const RESULT_SPIN := "스핀"
const RESULT_SPIN_N := "스핀 %d"
const RESULT_CONTACTS_N := "접촉 %d"
const RESULT_WINNER := "승자"
const RESULT_DRAW := "무승부"
const KIND_BOX := OBSTACLE
const KIND_WALL := "벽"
const KIND_HARD := "강한 접촉"
const KIND_GRAZE := "스침"

# ---- 기록·리플레이 ----
const REC_TITLE := "기록"
const REC_EMPTY := "기록 없음"
const REC_REPLAY := REPLAY
const REC_COMPARE := "랩 비교"
const REC_DURATION := "주행 시간"
const REC_STREAK := CLEAN_STREAK
const REC_BEST := BEST_LAP
const REC_LINE_A := "흰 선"
const REC_LINE_B := "흐린 선"
const REC_ALL := "전체"
const REC_VS := "%s 대 %s"
const REC_COMPARE_CANCEL := "비교 취소"
const REC_DELETE_CONFIRM := CONFIRM_DELETE
const REC_SECTOR := "섹터 %d"
const REC_LAP_TIME := "랩 타임"
const REC_CAR_SETTING := "차 설정"
const REC_UNKNOWN := "알 수 없음"
const REPLAY_PAUSE := "일시 정지"
const REPLAY_PLAY := "재생"
const REPLAY_CAMERA := "카메라"

# ---- 코스 목록·새 코스 ----
const COURSES_DRIVE := DRIVE
const COURSES_EDIT := "편집"
const COURSES_NEW := "새로 만들기"
const COURSES_BAG := "bag에서 가져오기"
const COURSES_MINE := "내 코스"
const COURSE_LENGTH := "길이"
const COURSE_MIN_WIDTH := "최소 폭"
const COURSE_SIZE := "크기"
const NEW_COURSE_MODE := "만들기 방식"
const NEW_COURSE_AUTO := "자동 생성"
const NEW_COURSE_BLANK := "직접 그리기"
const NEW_COURSE_REROLL := "다시 만들기"
const NEW_COURSE_W := "가로"
const NEW_COURSE_H := "세로"
const NEW_COURSE_WIDTHS := "폭"
const NEW_COURSE_HAIRPINS := "헤어핀"

# ---- 코스 편집기 ----
const EDIT_LAYOUT := "배치"
const EDIT_HOSE := "호스"
const EDIT_BOX := OBSTACLE
const EDIT_START := "출발선"
const EDIT_REVERSE := "방향 뒤집기"
const EDIT_SIZE := "크기"
const EDIT_W := "가로"
const EDIT_D := "세로"
const EDIT_H := "높이"
const EDIT_YAW := "방향"
const EDIT_ON := "등장"
const EDIT_OFF := "제거"
const EDIT_NO_OFF := NO_REMOVE
const EDIT_HOSE_D := "굵기"
const EDIT_HOSE_LEN := "호스 길이"
const EDIT_CUT := "끊기"
const EDIT_JOIN := "잇기"
const EDIT_ERASE := "지우기"
const EDIT_LENGTH := "길이"
const EDIT_MIN_WIDTH := "최소 폭"
const EDIT_TEST := "시험 주행"
const EDIT_UNDO := "실행 취소"
const EDIT_REDO := "다시 실행"
const EDIT_BOX_COUNT := OBSTACLE
const EDIT_GAP := "최소 통과 폭"
const EDIT_STATE := "상태"
const EDIT_BLOCKED := "통과 불가"
const EDIT_PASSABLE := "통과 가능"
const EDIT_LOOP := "루프"
const EDIT_CLOSED := "닫힘"
const EDIT_OPEN := "열림"
const EDIT_NARROW := "좁은 구간"
const EDIT_RADIUS := "최소 코너 반경"
const EDIT_NEW_COURSE := "새로 만들기"
const EDIT_NEW_LAYOUT := "새 배치"
const EDIT_LAYOUT_N := "배치 %d"
const EDIT_DELETE_CONFIRM := CONFIRM_DELETE
const EDIT_LEAVE := LEAVE_UNSAVED

# ---- bag 가져오기 ---- (단계 이름은 '준비·로딩·실패'의 BAG_STEP_*)
const BAG_TITLE := "가져오기"
const BAG_BROWSE := "찾아보기"
const BAG_FOLDER := "bag 폴더"
const BAG_UNMEASURED := "측정 못 한 항목"
const BAG_PLACE_VALUES := "장소 파라미터"
const BAG_PLACE := "장소"
const BAG_MORE_REC := "더 녹화하면 측정 가능"
const BAG_NOT_DRIVING := "주행으로 측정 불가"
const BAG_ATTACH := "코스에 적용"
const BAG_NO_ATTACH := "적용 안 함"
const BAG_NO_MAP := "맵 없음"
const BAG_NEW_CAR := "새 차"
const BAG_OVERWRITE := "덮어쓰기"
const BAG_OVERWRITE_X := "%s 덮어쓰기"
const BAG_NO_SAVE := "저장 안 함"
const BAG_DRIVE := DRIVE

# ---- 차고 ---- (항목 이름은 서버 cars.py)
const GARAGE_TITLE := "차고"
const GARAGE_CHASSIS := "섀시"
const GARAGE_TIRES := "타이어"
const GARAGE_DRIVE := "구동"
const GARAGE_STEERING := STEER
const GARAGE_SENSORS := "센서"
const GARAGE_COMPUTE := "컴퓨터"
const GARAGE_LOOKS := "외관"
const GARAGE_SAVE_AS := "다른 이름으로 저장"
const GARAGE_DEFAULTS := "기본값 복원"
const GARAGE_COMPAT := "호환 드라이버"
const GARAGE_SAVED := "저장됨"
const GARAGE_SAVE_NEW := "새 차로 저장"
const GARAGE_NO_PICK := "선택 불가"
const GARAGE_OUT_RANGE := "학습 범위 밖"
const GARAGE_3D := "3D 단면"
const GARAGE_SRC := "출처"
const GARAGE_SRC_SPEC := "제원"
const GARAGE_SRC_SPEC_DOC := "제원표"
const GARAGE_SRC_ASSUMED := "가정"          # "추정"은 서버 출처 estimated가 이미 씀
const GARAGE_SRC_STATE := "상태"
const GARAGE_SRC_UNCONFIRMED := "미확인"
const GARAGE_DELETE_CONFIRM := CONFIRM_DELETE
const GARAGE_LEAVE := LEAVE_UNSAVED

# ---- 훈련 목록 ----
const TRAIN_TITLE := "훈련"
const GOAL_BOX := OBSTACLE
const GOAL_REHIT := "재접촉"
const GOAL_STALL := "5초 정지"
const GOAL_BEST := BEST_LAP
const RUN_RUNNING := "진행 중"
const RUN_DONE := "종료"
const TRAIN_EVAL := "평가"
const COND_COMP := "대회 규칙 · 대회 차"
const COND_RULES := "대회 규칙 · 기본 차"
const COND_REAL := "일반 평가 · 기본 차"
const COND_REAL_SENSORS := "일반 평가 + 센서 · 기본 차"
const TRAIN_REFRESH := "새로 고침"
const TRAIN_READ_AT := "마지막 확인"
const TRAIN_UNREACHABLE := "연결 안 됨"
const TRAIN_OLDER_N := "이전 학습 %d개"
const TRAIN_LEFT := "%s 남음"
const TRAIN_NO_RUNS := "학습 없음"
const TRAIN_WATCH := "관전"
const TRAIN_NEW := "새 훈련"
const TIME_H := "%d시간"
const TIME_HM := "%d시간 %d분"
const TIME_M := "%d분"
const TIME_0M := "0분"
const COUNT_N := "%d개"

# ---- 훈련 · 고른 학습(오른쪽) ----
const TRAIN_CKPT := "체크포인트"
const SIDE_BOX := "장애물 접촉"
const SIDE_REHIT := GOAL_REHIT
const SIDE_STALL := GOAL_STALL
const SIDE_BEST := BEST_LAP
const TRAIN_UNSCORED := "평가 전"
const TRAIN_TRY := "시험 주행"
const TRAIN_COMPARE := "비교"
const TRAIN_DETAILS := "상세 정보"
const TRAIN_STOP := "중지"
const TRAIN_STOP_CONFIRM := "정말 중지: %s"
const TRAIN_FETCH_FAIL := "받기 실패"
const DETAIL_RECIPE := "구성"
const DETAIL_PLACE := "위치"
const DETAIL_PER_UPDATE := "업데이트당"
const DETAIL_QUESTION := "질문"
const G_LAPS_PER_MIN := "분당 랩 수"
const G_CONTACTS_PER_MIN := "분당 접촉"
const G_CLEAN_TIME := "클린 랩 타임 s · 분당 랩 수"
const G_CONTACTS_CLEAN := "분당 접촉 · 클린 랩 %"
const G_SPEED := "평균 속도 m/s"
const G_STOPPED := "정지 %"

# ---- 훈련 · 비교 ----
const CMP_EVAL := TRAIN_EVAL
const CMP_BASE := "비교 기준"
const CMP_STALL := "5초 이상 정지 세션"
const CMP_BEST := BEST_LAP
const CMP_BOX := SIDE_BOX

# ---- 훈련 · 새 훈련 ---- (모드 값 특화 · 범용은 서버 training.py)
const NEW_NAME := "이름"
const NEW_QUESTION := "질문"
const NEW_COURSES := COURSE
const NEW_RECIPE := "구성"
const NEW_INIT := "시작 체크포인트"
const NEW_WHERE := "실행 위치"
const NEW_LAUNCH := "학습 시작"
const NEW_MODE := MODE
const NEW_WORLD := "학습 환경"
const NEW_COMMAND := "명령"
const NEW_INCLUDED := "포함"
const NEW_NO_GPU := "사용 가능한 GPU 없음"

# ---- 훈련 · 관전 ----
const WATCH_CUR := CUR_LAP
const WATCH_CONTACT := CONTACT
const WATCH_RUN := "학습"
const WATCH_UPDATE := "업데이트"
const WATCH_CAR := CAR
const WATCH_TRENDS := "그래프"
const WATCH_UPDATING := "업데이트 중"
const WATCH_G_LAPS_PER_MIN := G_LAPS_PER_MIN
const WATCH_G_CONTACTS_PER_MIN := G_CONTACTS_PER_MIN
const WATCH_G_SPEED := G_SPEED
const WATCH_G_STOPPED := G_STOPPED

# ---- 설정 ----
const SET_TITLE := SETTINGS
const SET_GFX := "그래픽"
const SET_QUALITY := "그래픽 품질"
const SET_GENERAL := "일반"
const Q_AUTO := "자동"
const Q_LOW := "낮음"
const Q_MID := "중간"
const Q_HIGH := "높음"
const Q_CUSTOM := "사용자 지정"
const Q_AUTO_AS := "자동 · %s"
const GFX_SCALE := "렌더링 해상도"
const GFX_SHADOWS := "그림자 품질"
const GFX_AA := "안티에일리어싱"
const GFX_EFFECTS := "화면 효과"
const GFX_FLEET := "관전 차량"
const FLEET_BOX := "상자"
const FLEET_LITE := "간략 모델"
const FLEET_MODEL := "모델"
const SET_COUNTDOWN := "카운트다운"
const SET_AUTO_UPDATE := "자동 업데이트"
const SET_NEXT_RUN := " · 다음 실행부터"
const SET_FPS_CAP := "프레임 레이트 제한"
const SET_NO_CAP := "무제한"
const SET_VSYNC := "수직 동기"
const SET_WINDOW := "화면 모드"
const SET_FULLSCREEN := "전체 화면"
const SET_WINDOWED := "창"
