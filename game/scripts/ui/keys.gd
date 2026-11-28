## 입력 맵(텍스트 표). project.godot의 [input] 직렬화 대신 여기 한 곳에 둔다 — 에이전트가 읽고 고치기 쉽다.
## 키 안내 띠(HintBar)도 이 표에서 글자를 가져온다(03_ia.md §6).
class_name Keys
extends RefCounted

## 동작 이름 -> [키 목록, 안내 글자, 키 딱지 글자]
const ACTIONS := {
	"race_toggle": [[KEY_SPACE], "출발 · 일시정지", "Space"],
	"race_reset": [[KEY_R], "처음부터", "R"],
	"camera_next": [[KEY_C], "카메라", "C"],
	"lidar_toggle": [[KEY_L], "LiDAR", "L"],
	"app_quit": [[KEY_F10], "앱 끝내기", "F10"],
	# M1 레이스 화면(화면에 안내 줄은 두지 않는다: PM 11-28)
	"race_end": [[KEY_ESCAPE], "끝내고 결과 보기", "Esc"],
	"speed_up": [[KEY_EQUAL, KEY_KP_ADD], "배속 올림", "+"],
	"speed_down": [[KEY_MINUS, KEY_KP_SUBTRACT], "배속 내림", "−"],
	"view_laps": [[KEY_K], "바퀴 기록", "K"],
	"view_gauge": [[KEY_G], "계기", "G"],
	"view_scope": [[KEY_O], "LiDAR 위에서", "O"],
	"view_plan": [[KEY_T], "궤적", "T"],
	"ui_go": [[KEY_ENTER, KEY_KP_ENTER], "출발", "Enter"],
	# M2: 주 버튼 바로 가기(SPEC §4-5, 화면에 안내 없음), 편집, 표시 층(SPEC §4-8)
	"ui_primary": [[KEY_SPACE], "주 버튼", "Space"],
	"edit_rot_left": [[KEY_Q], "왼쪽으로 돌리기", "Q"],
	"edit_rot_right": [[KEY_E], "오른쪽으로 돌리기", "E"],
	"edit_delete": [[KEY_DELETE], "지우기", "Delete"],
	"layer_1": [[KEY_1], "미니맵", "1"],
	"layer_2": [[KEY_2], "LiDAR", "2"],
	"layer_3": [[KEY_3], "드라이버 궤적", "3"],
	"layer_4": [[KEY_4], "조향·가감속", "4"],
	"layer_5": [[KEY_5], "바퀴 기록", "5"],
	# 11-29: BEV 확대·축소(휠과 같음)
	"zoom_in": [[KEY_PAGEUP], "확대", "PageUp"],
	"zoom_out": [[KEY_PAGEDOWN], "축소", "PageDown"],
}

## 게임패드 단추 -> 동작(같은 표)
const PAD := {
	"ui_primary": [JOY_BUTTON_START],
	"edit_rot_left": [JOY_BUTTON_LEFT_SHOULDER],
	"edit_rot_right": [JOY_BUTTON_RIGHT_SHOULDER],
	"edit_delete": [JOY_BUTTON_X],
	"race_toggle": [JOY_BUTTON_START],
	"camera_next": [JOY_BUTTON_Y],
}


static func install() -> void:
	for action in ACTIONS:
		if InputMap.has_action(action):
			continue
		InputMap.add_action(action)
		for k in ACTIONS[action][0]:
			var ev := InputEventKey.new()
			ev.physical_keycode = k
			InputMap.action_add_event(action, ev)
		for b in PAD.get(action, []):
			var jb := InputEventJoypadButton.new()
			jb.button_index = b
			InputMap.action_add_event(action, jb)
	# Space는 주 버튼 바로 가기다. Godot 기본 ui_accept의 Space를 빼야 초점 단추가 Space를 먼저 먹지 않는다
	if InputMap.has_action("ui_accept"):
		for ev in InputMap.action_get_events("ui_accept"):
			if ev is InputEventKey and ((ev as InputEventKey).keycode == KEY_SPACE or (ev as InputEventKey).physical_keycode == KEY_SPACE):
				InputMap.action_erase_event("ui_accept", ev)
