## 레이스 준비(round3 02): 코스 / 드라이버 / 방식 / 시간 / 상자 / 상자 치움 → 출발. 값 줄에서 좌우로 바꾸면 장면이 바로 바뀐다.
## 상자 = 사람이 붙인 배치 이름(코스 편집에서 저장) 또는 "무작위 #번호" 또는 "없음". 막힌 배치를 고르면 값에 "막힘"이
## 붙고, 출발을 한 번 더 눌러야 출발한다(한 번 확인). 실행 = 실차 방식 | 이상 실행(PM 11-29: 진단에 쓰는 전환이라 둔다,
## 고른 값은 Prefs에 남는다. 기준선 드라이버는 직접 명령이라 바꿀 수 없음). 물리 프로필(기본)은 차고가 생길 때까지 기본값.
## 방식(M7-A): 예선 | 본선(규칙 형식 head_to_head, 1대1). 본선이면 방식 아래에 상대 드라이버 · 상대 차 · 목표 바퀴 줄이 생기고
## 줄 높이를 줄여 한 화면에 든다.
## (M7-X) 본선의 두 드라이버·두 차는 서버에 함께 달릴 수 있는지 묻는다(race_check): 서로 다른 학습된 드라이버(행마다 자기
## 실행기)·서로 다른 차(행마다 자기 값·조향표)는 된다. 안 되면(LiDAR 기종·차체 크기가 다름, 계획 추종 설정이 다른 저장 파일)
## 그 줄 값 뒤에 "함께 못 달림", 이유 문장은 아래 알림 줄에, 출발은 막는다. 장면에는 상대 출발선과 상대 차(반 바퀴 앞)가 보인다.
## (12-01 사용성) 값 줄은 눌러 고른 뒤에만 휠·끌기로 바뀐다(ValueRow). ‹ › 화살표는 바로 눌러도 된다. 마우스를 올리기만 하면
## 아무것도 바뀌지 않는다.
## (12-01 밤) 추종기 줄: 실차 방식(주행 조건 = 실차)에서 학습된 드라이버의 궤적을 누가 따라가나 -- 계획 추종 (기본) | MAP(서버 목록
## followers). 그때만 보인다. 고른 값은 Prefs("follower")에 남고 구성 follower로 넘어간다.
## (12-01) 장애물 놓기: 오른쪽 미리 보기를 누르거나 장애물 줄에서 Enter(두 번 누름) = 배치 상태(BoxPlacer). 위에서 보는 시점으로
## 바뀌고, 놓기·옮기기·돌리기·지우기·크기는 BoxPlacer, Esc = 나옴(원래 시점). 고친 배치는 저장 전에도 그 판에 쓰인다
## (boxes {source: list}). 장애물 줄 값 = 바탕 배치 이름 + ' · 수정'. '새 배치로 저장'·'덮어쓰기'(바탕이 저장된 배치일 때) =
## 코스의 배치 목록에. 서버 검사(layout_check, 1대1이면 상대 출발 자리도)의 문제 장애물은 붉은 테 + 까닭 낱말(배치 상태 밖에서도).
## (4차 SPEC §1.2) 세션 준비: '출발'을 누르면 0.3 s 뒤 값 줄이 서버가 보내는 단계 줄로(PrepView), 위 가운데에 준비 시계.
## 주 버튼은 사라지고 낱말은 '그만' 하나. 흐름(문턱·그만·실패·출발)은 main.gd가 정한다.
## 서버 목록(catalog)이 아직이면(붙는 중) 제목 옆에 '연결 중'(WaitMark: 0.3 s 넘을 때만, 끊기면 까닭 + 다시).
extends Control

signal go_pressed(spec: Dictionary)
signal back_pressed
signal pick_changed(pick: Dictionary)
signal placing_changed(on: bool)       # 배치 상태 들어감·나옴(main이 시점을 바꿈)
signal boxes_edited(boxes: Array)       # 배치 상태에서 고친 상자(main이 장면에 바로 그림)

const ROW := preload("res://scenes/ui/value_row.tscn")
const ROW_KEYS := [["course", Copy.COURSE], ["driver", Copy.DRIVER], ["car", Copy.CAR], ["exec", Copy.SETUP_EXEC],
	["follower", Copy.SETUP_FOLLOWER], ["rules", Copy.SETUP_MODE],
	["driver_b", Copy.SETUP_OPP_DRIVER], ["car_b", Copy.SETUP_OPP_CAR], ["laps", Copy.SETUP_LAPS],
	["duration", Copy.SETUP_DURATION], ["layout", Copy.SETUP_LAYOUT], ["remove", Copy.SETUP_REMOVE],
	["box_size", Copy.PLACE_SIZE]]
const RACE_KEYS := ["driver_b", "car_b", "laps"]
const LAPS_CHOICES := [3, 5, 10, 15, 20]
const ROW_H := 84
const ROW_H_RACE := 60
const ROW_H_TIGHT := 52             # 1대1 + 배치 상태(줄 13개)
const GAP_H := [32, 30]          # 줄과 출발 사이, 출발과 뒤로 사이(예선)
const GAP_H_RACE := [14, 12]
const RANDOM_MAX := 64
const DIAG_KEYS := ["steer_table", "plan_limits"]     # 서버 세션 구성의 추종기 설정(11-29 조향표 진단), 화면에 없음

var catalog: Dictionary = {}
var pick := {
	"course": "", "driver": "", "car": "", "exec": "real", "follower": "track", "physics": "", "rules": "",
	"duration_s": 90.0, "remove_at_s": 50.0,
	"boxes": {"source": "random", "seed": 1, "count": 3},
	"driver_b": "", "car_b": "", "laps": 10,
}
var layouts := {}                 # 코스 id -> layouts 메시지
var rows := {}
var connected := false
var _last_preview_key := ""
var _confirm_blocked := false
## (M7-X) 본선 두 드라이버·두 차 검사: 마지막으로 물은 열쇠, 받은 답({key, ok, reasons: [{row, text}]}), 알림 줄을 이 검사가 썼나
var _race_key := ""
var race_check: Dictionary = {}
var _race_msg := false
## 세션 준비 표시(PrepView)와 그 상태
var prep: PrepView
var _prep_on := false
var _col_tween: Tween
var link_wait: WaitMark                  # 목록(catalog)을 기다림(제목 옆)
## (12-01) 장애물 놓기
var world: Node3D                        # 장면(중심선을 읽음; main이 넣음)
var placer: BoxPlacer
var _placing := false
var _base: Dictionary = {}               # 고치기 전에 고른 배치(덮어쓰기·이름)
var _base_name := ""
var _pv_boxes: Array = []                # 지금 미리 보기의 상자와 검사
var _pv_check: Dictionary = {}
var _list_check: Dictionary = {}         # 고친 배치의 마지막 검사
var _check_seq := 1000000                # 코스 편집기의 검사 번호와 겹치지 않게
var _check_due := -1.0
var _save_words: MarginContainer
var save_wait: WaitMark
var _save_pending := false


func _ready() -> void:
	$Title.text = Copy.SETUP_TITLE
	%Go.text = Copy.SETUP_GO
	%Back.text = Copy.BACK
	%Go.pressed.connect(_on_go)
	%Back.pressed.connect(func(): back_pressed.emit())
	SimLink.data_received.connect(_on_data)
	_build_rows()
	_build_prep()
	_build_placer()
	link_wait = WaitMark.make("setup_link", Vector2.ZERO).beside($Title)
	add_child(link_wait)
	visibility_changed.connect(func():
		if visible and catalog.is_empty() and not link_wait.is_waiting():
			link_wait.begin(Copy.CONNECTING, [], -1.0, 20.0)
		elif not visible:
			link_wait.clear())


func _build_placer() -> void:
	if placer != null:
		return
	placer = BoxPlacer.new()
	placer.name = "Placer"
	placer.set_anchors_preset(Control.PRESET_FULL_RECT)
	placer.offset_left = 720                 # 왼쪽 기둥(값 줄·출발) 밖 = 코스 미리 보기
	add_child(placer)
	move_child(placer, 1)                    # 배경 그림자 위, 기둥·알림 아래
	placer.begin_asked.connect(begin_placing)
	placer.changed.connect(_on_boxes_edited)
	placer.selected.connect(func(_i): _refresh())
	(rows.layout as ValueRow).pressed.connect(func(): begin_placing() if not _placing else end_placing())
	_save_words = Kit.words([Copy.PLACE_SAVE_NEW, Copy.PLACE_OVERWRITE])
	_save_words.name = "PlaceWords"
	_save_words.visible = false
	$Column.add_child(_save_words)
	$Column.move_child(_save_words, %Rows.get_index() + 1)
	Kit.word_button(_save_words, Copy.PLACE_SAVE_NEW).pressed.connect(func(): save_layout(false))
	Kit.word_button(_save_words, Copy.PLACE_OVERWRITE).pressed.connect(func(): save_layout(true))
	save_wait = WaitMark.make("setup_layout_save", Vector2.ZERO).attach(Kit.word_button(_save_words, Copy.PLACE_SAVE_NEW))
	save_wait.retry_pressed.connect(func(): save_layout(false))
	add_child(save_wait)


## 배치 상태인가
func placing() -> bool:
	return _placing


## 배치 상태로: 지금 장애물(고친 배치면 그것, 아니면 미리 보기의 배치)을 받아 위에서 보는 시점으로
func begin_placing() -> void:
	if _placing or _prep_on or not connected or String(pick.course) == "":
		return
	_build_placer()
	var lm: Dictionary = layouts.get(String(pick.course), {})
	var src: Array = pick.boxes.get("list", []) if _is_list() else _pv_boxes
	var cl = world.track.get("centerline") if world != null and world.get("track") is Dictionary else null
	placer.begin(src, cl, lm.get("presets", []), int(lm.get("max_boxes", 18)))
	placer.set_check(_list_check if _is_list() else _pv_check)
	_placing = true
	if is_inside_tree():
		var fo := get_viewport().gui_get_focus_owner()
		if fo != null:
			fo.release_focus()
	placing_changed.emit(true)
	_refresh()


## 배치 상태에서 나옴(Esc·장애물 줄 다시 누름): 원래 시점, 고친 배치는 서버 미리 보기로 다시(검사 포함)
func end_placing() -> void:
	if not _placing:
		return
	_placing = false
	placer.end()
	placing_changed.emit(false)
	_last_preview_key = ""
	_refresh()
	focus_default()


func _is_list() -> bool:
	return String(pick.boxes.get("source", "")) == "list"


## 배치 상태에서 상자를 바꿈: 고른 값이 '고친 배치'(저장 전)가 되고, 0.25 s 뒤 서버 검사
func _on_boxes_edited(boxes: Array) -> void:
	if not _is_list():
		_base = pick.boxes.duplicate()
		_base_name = _choice_name(_base)
		if String(_base.get("source", "none")) == "none" or _base_name == "—":
			_base_name = Copy.PLACE_NONE
	var list: Array = []
	for b in boxes:
		list.append((b as Dictionary).duplicate())
	pick.boxes = {"source": "list", "list": list, "count": list.size(), "name": Copy.SETUP_EDITED_NAME % _base_name}
	_list_check = {}
	_confirm_blocked = false
	_check_due = App.elapsed_s() + 0.25
	boxes_edited.emit(list)
	_refresh()


func _request_check() -> void:
	if not _is_list():
		return
	_check_seq += 1
	var m := {"course": String(pick.course), "boxes": pick.boxes.get("list", []), "seq": _check_seq}
	if is_race():
		m["rules"] = pick.rules                  # 1대1: 상대 출발 자리도 비어야 함
	SimLink.request("layout_check", m)


## 고친 배치를 코스의 배치 목록에: 새 이름(배치 n) 또는 바탕 배치 덮어쓰기
func save_layout(overwrite: bool) -> void:
	if not _is_list() or not connected:
		return
	var doc := {"boxes": pick.boxes.get("list", [])}
	if overwrite and String(_base.get("source", "")) == "layout":
		doc["id"] = String(_base.get("id", ""))
		doc["name"] = _base_name
	else:
		var names: Array = layouts.get(String(pick.course), {}).get("items", []).map(func(it): return String(it.name))
		var n := 1
		while names.has(Copy.EDIT_LAYOUT_N % n):
			n += 1
		doc["name"] = Copy.EDIT_LAYOUT_N % n
	_save_pending = true
	save_wait.begin(Copy.SAVING, ["layout_save"])
	SimLink.request("layout_save", {"course": String(pick.course), "layout": doc})


## main이 넘기는 미리 보기(주행 준비): 그 상자와 검사. 배치 상태 밖이면 막힌 장애물을 표시
func bind_preview(pv: Dictionary) -> void:
	_pv_boxes = pv.get("boxes", [])
	_pv_check = pv.get("check", {}) if pv.get("check") is Dictionary else {}
	if _is_list():
		_list_check = _pv_check
	_build_placer()
	placer.show_boxes(_pv_boxes, _pv_check)
	_refresh()


func _process(_dt: float) -> void:
	if _check_due > 0.0 and App.elapsed_s() >= _check_due:
		_check_due = -1.0
		_request_check()


func _build_prep() -> void:
	if prep != null:
		return
	prep = PrepView.new()
	prep.name = "Prep"
	add_child(prep)
	prep._build()


func _build_rows() -> void:
	if not rows.is_empty():
		return
	for kv in ROW_KEYS:
		var r: ValueRow = ROW.instantiate()
		%Rows.add_child(r)
		r.setup(kv[0], kv[1])
		r.custom_minimum_size.y = ROW_H       # 줄 8개(M3에 "차" 줄이 돌아옴)가 출발·뒤로와 함께 1200 안에 들게(본선 11줄은 ROW_H_RACE)
		r.stepped.connect(_on_step)
		rows[kv[0]] = r


func set_message(text: String) -> void:
	%Message.text = text


func focus_default() -> void:
	if _prep_on:
		var t := prep.focus_target()
		if t != null and t.is_visible_in_tree():
			t.grab_focus()
		return
	if %Go.disabled:
		_blocking_row().grab_focus()
		return
	%Go.grab_focus()


## 출발을 막은 줄(초점을 둘 곳): 내 드라이버, 1v1의 상대, 그 밖에는 코스 줄
func _blocking_row() -> Control:
	if pick.driver != "" and not (driver_runnable(String(pick.driver)) and driver_has_file(String(pick.driver))):
		return rows.driver
	if is_race() and rows.has("driver_b"):
		return rows.driver_b
	return rows.course


# ------------------------------------------------------------------ 세션 준비(4차 SPEC §1.2)
func prep_active() -> bool:
	return _prep_on


## '출발'을 누른 순간: 고른 값은 그대로 두고 입력을 막는다(문턱 0.3 s 동안 화면은 바뀌지 않음)
func prep_begin(now: float) -> void:
	_build_prep()
	_prep_on = true
	prep.begin(now)
	if is_inside_tree():
		var fo := get_viewport().gui_get_focus_owner()
		if fo != null and is_ancestor_of(fo):
			fo.release_focus()


## 문턱을 넘음: 값 줄이 0.2 s에 단계 줄로 바뀌고 준비 시계가 나타난다
func prep_show() -> void:
	_build_prep()
	prep.appear()
	if _col_tween != null:
		_col_tween.kill()
	_col_tween = create_tween()
	_col_tween.tween_property($Column, "modulate:a", 0.0, PrepView.FADE_S)
	_col_tween.tween_callback(func(): $Column.visible = false)
	%Message.visible = false
	focus_default()


## 준비가 끝나 출발로: 기둥이 0.2 s에 사라진다(main이 그 뒤 주행 화면으로)
func prep_leave() -> void:
	if prep.visible:
		create_tween().tween_property(prep, "modulate:a", 0.0, PrepView.FADE_S)


## 그만·뒤로·출발 뒤: 보통 준비 화면으로 되돌린다
func prep_end() -> void:
	_prep_on = false
	if _col_tween != null:
		_col_tween.kill()
		_col_tween = null
	if prep != null:
		prep.hide_now()
	$Column.visible = true
	$Column.modulate.a = 1.0
	%Message.visible = true


# ------------------------------------------------------------------ 목록
func bind_catalog(cat: Dictionary) -> void:
	_build_rows()
	catalog = cat
	if link_wait != null:
		link_wait.done()
	var drivers: Array = cat.get("drivers", [])
	if pick.course == "" and cat.get("courses", []).size() > 0:
		pick.course = cat.courses[0].id
	if pick.driver == "":
		for d in drivers:
			if bool(d.get("available", true)):
				pick.driver = d.id
				break
	if pick.physics == "":
		pick.physics = _default_id(cat.get("physics", []))
	# 차(M3): 차고의 차. 고른 차는 Prefs에 남는다. 없으면 기본 차
	var cars: Array = cat.get("cars", [])
	var saved_car := String(Prefs.get_value("car", ""))
	if pick.car == "" or _find(cars, String(pick.car)).is_empty():
		pick.car = saved_car if not _find(cars, saved_car).is_empty() else (String(cars[0].id) if not cars.is_empty() else "")
	var saved_exec := String(Prefs.get_value("exec", ""))
	if saved_exec in _ids(cat.get("execs", [])):
		pick.exec = saved_exec
	# (12-01) 실차 방식의 추종기: 남긴 값이 목록에 있으면 그것, 아니면 목록의 기본(계획 추종)
	var followers: Array = cat.get("followers", [])
	var saved_f := String(Prefs.get_value("follower", ""))
	pick.follower = saved_f if saved_f in _ids(followers) else (_default_id(followers) if not followers.is_empty() else "track")
	if pick.rules == "":
		pick.rules = _default_id(_rules_list())
		_apply_rule_defaults(_find(_rules_list(), pick.rules))
	_request_layouts()
	_refresh()


func _request_layouts() -> void:
	if connected and pick.course != "":
		SimLink.request("layouts", {"course": String(pick.course)})


func _on_data(kind: String, m: Dictionary) -> void:
	if kind == "layouts":
		layouts[String(m.get("course", ""))] = m
		if String(m.get("course", "")) == String(pick.course):
			_refresh()
	elif kind == "race_check":
		set_race_check(m)
	elif kind == "check" and int(m.get("seq", -1)) == _check_seq and _is_list():
		_list_check = m.get("check", {})
		placer.set_check(_list_check)
		_refresh()
	elif kind == "layout" and _save_pending and bool(m.get("saved", false)) and String(m.get("course", "")) == String(pick.course):
		_save_pending = false
		save_wait.done()
		var lay: Dictionary = m.get("layout", {})
		pick.boxes = {"source": "layout", "id": String(lay.get("id", "")), "count": int(pick.boxes.get("count", 3))}
		_list_check = {}
		_base = {}
		if _placing:
			placer.set_check(m.get("check", {}))
		_refresh()


## (M7-X) 서버의 본선 검사 답: 지금 고른 값의 답이면 반영(늦게 온 옛 답은 버림)
func set_race_check(m: Dictionary) -> void:
	if String(m.get("key", "")) != _race_key:
		return
	race_check = m
	_refresh()


## 지금 고른 본선 두 드라이버·두 차의 열쇠(답을 맞춰 보는 값)
func _race_pick_key() -> String:
	return JSON.stringify([pick.driver, pick.car, pick.driver_b, pick.car_b, pick.exec if _learned() else "real"])


## 지금 고른 값의 검사 답이 "못 달림"인가(답이 아직 없으면 false: 서버가 세션을 만들 때 같은 검사로 다시 막는다)
func race_blocked() -> bool:
	return is_race() and String(race_check.get("key", "")) == _race_key and _race_key != "" and not bool(race_check.get("ok", true))


## 못 달리는 이유 중 그 줄에 걸린 것(줄 값 뒤 "함께 못 달림")
func _race_row_blocked(row: String) -> bool:
	if not race_blocked():
		return false
	for r in race_check.get("reasons", []):
		if String((r as Dictionary).get("row", "")) == row:
			return true
	return false


func _request_race_check() -> void:
	var key := _race_pick_key()
	if key == _race_key:
		return
	_race_key = key
	race_check = {}
	if connected:
		SimLink.request("race_check", {"key": key, "driver": pick.driver, "car": pick.car, "driver_b": pick.driver_b,
			"car_b": pick.car_b, "exec": pick.exec if _learned() else "real"})


## 고른 차로 달릴 수 있는 드라이버(서버의 센서 호환 검사: no = 학습 때와 빔·시야·주기가 달라 고를 수 없음)
func driver_runnable(did: String) -> bool:
	return driver_level(did) != "no"


## 고른 차에서 드라이버의 호환 수준: ok | adapt(센서를 바꿔 읽음: 3D 차의 FTG = 수평 단면) | warn | no
func driver_level(did: String) -> String:
	var c := _find(catalog.get("cars", []), String(pick.car))
	return String((c.get("compat", {}) as Dictionary).get(did, "ok"))


## 고를 수 있는 드라이버: 센서가 맞는 드라이버 전부. 저장 파일이 없는 학습된 드라이버도 목록에 남고 값 뒤에 "체크포인트 없음"
## (새 저장소: 받지 않은 드라이버가 있다는 것을 보이고 출발은 막음 -- "센서 다름"과 같은 '달릴 수 없음' 표시)
func _runnable_drivers() -> Array:
	return _ids(catalog.get("drivers", [])).filter(func(i): return driver_runnable(String(i)))


## 그 드라이버의 저장 파일이 이 PC에 있나(기준선은 늘 있음: 서버가 바탕 파일을 만든다)
func driver_has_file(did: String) -> bool:
	return bool(_driver(did).get("available", true))


## 차 목록이 바뀌면(차고에서 저장·지움) 목록만 바꿔 넣는다
func set_cars(items: Array) -> void:
	catalog["cars"] = items
	if _find(items, String(pick.car)).is_empty() and not items.is_empty():
		pick.car = String(items[0].id)
	_refresh()


func _rules_list() -> Array:
	return catalog.get("rules", []).filter(func(r): return bool(r.get("available", true)) and r.get("format") in ["qualifier", "head_to_head"])


## 본선(1대1)을 골랐나
func is_race() -> bool:
	return String(_rule().get("format", "")) == "head_to_head"


func _driver(did: String) -> Dictionary:
	return _find(catalog.get("drivers", []), did)


func _is_learned(did: String) -> bool:
	return String(_driver(did).get("kind", "learned")) == "learned"


## 상대 드라이버로 고를 수 있나: 상대 차로 달릴 수 있으면(M7-X: 서로 다른 학습된 드라이버도 -- 행마다 자기 실행기. 두 저장
## 파일이 한 시뮬에 못 들어가는 경우는 서버 검사(race_check)가 이유와 함께 알린다)
func opp_runnable(did: String) -> bool:
	var c := _find(catalog.get("cars", []), String(pick.car_b))
	return String((c.get("compat", {}) as Dictionary).get(did, "ok")) != "no"


func _opp_drivers() -> Array:
	return _ids(catalog.get("drivers", [])).filter(func(i): return opp_runnable(String(i)))


## 본선의 상대를 맞춘다: 비었거나 못 고르는 값이면 내 드라이버(같은 드라이버끼리는 늘 됨)·내 차
func _fix_opp() -> void:
	var cars: Array = catalog.get("cars", [])
	if String(pick.car_b) == "" or _find(cars, String(pick.car_b)).is_empty():
		pick.car_b = String(pick.car)
	if String(pick.driver_b) == "" or _driver(String(pick.driver_b)).is_empty() or not opp_runnable(String(pick.driver_b)):
		var ds := _opp_drivers().filter(func(i): return driver_has_file(String(i)))
		pick.driver_b = String(pick.driver) if opp_runnable(String(pick.driver)) else (String(ds[0]) if not ds.is_empty() else "")


func _laps_choices() -> Array:
	var out: Array = LAPS_CHOICES.duplicate()
	var dflt := int((_rule().get("win", {}) as Dictionary).get("first_to_laps", 10)) if _rule().get("win") is Dictionary else 10
	if not out.has(dflt):
		out.append(dflt)
		out.sort()
	return out


func _default_id(items: Array) -> String:
	for it in items:
		if bool(it.get("default", false)):
			return String(it.id)
	return String(items[0].id) if items.size() > 0 else ""


func _find(items: Array, ident: String) -> Dictionary:
	for it in items:
		if String(it.id) == ident:
			return it
	return {}


func _apply_rule_defaults(r: Dictionary) -> void:
	if r.is_empty():
		return
	pick.duration_s = float(r.duration_s.get("v", 90))
	pick.boxes.count = maxi(1, int(r.boxes.get("count", 3)))
	pick.remove_at_s = float(r.boxes.get("remove_at_s", 0))
	if r.get("win") is Dictionary:
		pick.laps = int((r.win as Dictionary).get("first_to_laps", pick.laps))


# ------------------------------------------------------------------ 줄 값
func _course() -> Dictionary:
	return _find(catalog.get("courses", []), String(pick.course))


func _rule() -> Dictionary:
	return _find(_rules_list(), String(pick.rules))


func _learned() -> bool:
	if is_race() and _is_learned(String(pick.driver_b)):
		return true                      # 본선: 둘 중 하나라도 학습된 드라이버면 실행 방식이 뜻을 가짐(그 차에만)
	return String(_find(catalog.get("drivers", []), String(pick.driver)).get("kind", "learned")) == "learned"


## (12-01) 추종기 줄이 뜻을 가지나: 학습된 드라이버가 실차 방식으로 달리고, 서버 목록에 추종기가 있을 때
func _follower_shown() -> bool:
	return _learned() and String(pick.exec) == "real" and not catalog.get("followers", []).is_empty()


func _remove_choices() -> Array:
	var out: Array = []
	for v in _rule().get("boxes", {}).get("remove_choices", []):
		if float(v) > 0.0 and float(v) < float(pick.duration_s):
			out.append(int(v))
	out.append(-1)
	return out


## 상자 값 목록: 없음, 저장된 배치(이름), 무작위 #1..
func _layout_choices() -> Array:
	var out: Array = [{"source": "none"}]
	var c := _course()
	var lm: Dictionary = layouts.get(String(pick.course), {})
	for it in lm.get("items", []):
		out.append({"source": "layout", "id": String(it.id), "name": String(it.name), "status": String(it.get("status", "ok"))})
	if bool(lm.get("random", c.get("random_layouts", false) or int(c.get("saved_layouts", 0)) > 0)):
		var n := mini(int(lm.get("random_n", RANDOM_MAX)), RANDOM_MAX)
		for k in range(1, n + 1):
			out.append({"source": "random", "seed": k})
	return out


func _choice_index(list: Array) -> int:
	return _choice_index_of(list, pick.boxes)


func _choice_index_of(list: Array, b: Dictionary) -> int:
	for i in list.size():
		var c: Dictionary = list[i]
		if String(c.source) != String(b.get("source", "")):
			continue
		if c.source == "layout" and String(c.id) == String(b.get("id", "")):
			return i
		if c.source == "random" and int(c.seed) == int(b.get("seed", 1)):
			return i
		if c.source == "none":
			return i
	return -1


func _cycle(list: Array, cur: Variant, d: int) -> Variant:
	if list.is_empty():
		return cur
	var i := list.find(cur)
	if i < 0:
		i = 0
	else:
		i = (i + d + list.size()) % list.size()
	return list[i]


func _ids(items: Array, only_available: bool = false) -> Array:
	var out: Array = []
	for it in items:
		if not only_available or bool(it.get("available", true)):
			out.append(String(it.id))
	return out


func _on_step(key: String, d: int) -> void:
	if _prep_on:
		return
	match key:
		"course":
			if _placing:
				end_placing()
			pick.course = _cycle(_ids(catalog.get("courses", [])), String(pick.course), d)
			pick.boxes = {"source": "random", "seed": 1, "count": int(pick.boxes.get("count", 3))}
			_request_layouts()
		"driver":
			pick.driver = _cycle(_runnable_drivers(), String(pick.driver), d)
			if is_race():
				_fix_opp()
		"driver_b":
			pick.driver_b = _cycle(_opp_drivers(), String(pick.driver_b), d)
		"car_b":
			pick.car_b = _cycle(_ids(catalog.get("cars", [])), String(pick.car_b), d)
			_fix_opp()
		"laps":
			pick.laps = int(_cycle(_laps_choices(), int(pick.laps), d))
		"car":
			pick.car = _cycle(_ids(catalog.get("cars", [])), String(pick.car), d)
			Prefs.set_value("car", pick.car)
		"exec":
			if _learned():
				pick.exec = _cycle(_ids(catalog.get("execs", [])), String(pick.exec), d)
				Prefs.set_value("exec", pick.exec)
		"follower":
			if _follower_shown():
				pick.follower = _cycle(_ids(catalog.get("followers", [])), String(pick.follower), d)
				Prefs.set_value("follower", pick.follower)
		"rules":
			pick.rules = _cycle(_ids(_rules_list()), String(pick.rules), d)
			_apply_rule_defaults(_rule())
			if is_race():
				_fix_opp()
		"duration":
			var durs: Array = _rule().get("duration_s", {}).get("choices", [pick.duration_s])
			pick.duration_s = float(_cycle(durs.map(func(v): return int(v)), int(pick.duration_s), d))
		"layout":
			var list := _layout_choices()
			var i := _choice_index(list) if not _is_list() else _choice_index_of(list, _base)
			if _placing:
				end_placing()
			var c: Dictionary = list[(maxi(i, 0) + d + list.size()) % list.size()] if i >= 0 else list[0]
			var cnt := int(pick.boxes.get("count", 3))
			pick.boxes = c.duplicate()
			pick.boxes.erase("name")
			pick.boxes.erase("status")
			pick.boxes["count"] = maxi(cnt, 1)
			_list_check = {}
		"box_size":
			if placer != null and _placing:
				placer.step_size(d)
			return
		"remove":
			var cur := int(pick.remove_at_s) if pick.remove_at_s != null and float(pick.remove_at_s) > 0.0 else -1
			var v := int(_cycle(_remove_choices(), cur, d))
			pick.remove_at_s = float(v) if v > 0 else null
	_confirm_blocked = false
	_refresh()


func _rule_name(r: Dictionary) -> String:
	if String(r.get("format", "")) == "head_to_head":
		return Copy.SETUP_H2H
	var short := String(r.get("short", r.get("name", "—")))
	var same := _rules_list().filter(func(x): return String(x.get("short", "")) == short).size()
	return short if same <= 1 else String(r.get("name", short))


## 고른 배치의 이름(뒤붙이 없이)
func _choice_name(b: Dictionary) -> String:
	match String(b.get("source", "none")):
		"layout":
			for it in layouts.get(String(pick.course), {}).get("items", []):
				if String(it.id) == String(b.get("id", "")):
					return String(it.name)
			return "—"
		"random":
			return Copy.SETUP_RANDOM % int(b.get("seed", 1))
		"list":
			return _base_name if _base_name != "" else Copy.PLACE_NONE
	return Copy.NONE


func _layout_text() -> String:
	var b: Dictionary = pick.boxes
	var out := _choice_name(b)
	match String(b.get("source", "none")):
		"list":
			out += Copy.SETUP_EDITED
		"random":
			# (새 저장소) 저장된 배치 은행이 없는 PC: 같은 번호도 은행 배치가 아니라 무작위로 놓인다
			if bool(_course().get("saved_missing", false)):
				out += Copy.SETUP_NO_BANK
	return out + (Copy.SETUP_BLOCKED if blocked() else "")


## 고른 배치가 막혔나: 저장된 배치 = 저장 때의 검사, 고친 배치 = 마지막 검사, 무작위 = 미리 보기의 검사
func blocked() -> bool:
	var b: Dictionary = pick.boxes
	match String(b.get("source", "")):
		"layout":
			for it in layouts.get(String(pick.course), {}).get("items", []):
				if String(it.id) == String(b.get("id", "")):
					return String(it.get("status", "ok")) == "blocked"
		"list":
			return String(_list_check.get("status", "ok")) == "blocked"
		"random":
			return String(_pv_check.get("status", "ok")) == "blocked"
	return false


func _refresh() -> void:
	if catalog.is_empty():
		return
	var name_of := func(items: Array, ident: String) -> String:
		return String(_find(items, ident).get("name", "—"))
	rows.course.set_value(name_of.call(catalog.get("courses", []), pick.course))
	var has_file := driver_has_file(String(pick.driver))
	var car_ok := driver_runnable(String(pick.driver)) and has_file
	var suffix := "" if driver_runnable(String(pick.driver)) else Copy.SETUP_SENSOR_DIFF
	if driver_level(String(pick.driver)) == "adapt":
		suffix = Copy.SETUP_3D                 # (M6-S 3단계) 3D 차: 수평 단면을 2D 부채꼴로 읽어 달림
	if not has_file:
		suffix = Copy.SETUP_NO_CKPT
	rows.driver.set_value(name_of.call(catalog.get("drivers", []), pick.driver) + suffix)
	rows.driver.set_value_color(null if car_ok else Color(Look.WHITE, 0.3))
	rows.car.set_value(name_of.call(catalog.get("cars", []), pick.car), catalog.get("cars", []).size() > 1)
	var learned := _learned()
	rows.exec.set_value(name_of.call(catalog.get("execs", []), pick.exec if learned else "real"), learned)
	rows.follower.visible = _follower_shown()
	if rows.follower.visible:
		rows.follower.set_value(name_of.call(catalog.get("followers", []), pick.follower), catalog.get("followers", []).size() > 1)
	rows.rules.set_value(_rule_name(_rule()), _rules_list().size() > 1)
	var race := is_race()
	var opp_ok := true
	for k in RACE_KEYS:
		(rows[k] as Control).visible = race
	# 배치 상태·고친 배치: 크기 줄·저장 낱말이 더해지므로 줄을 낮춰 출발·뒤로가 한 화면에 들게
	var compact := _placing or _is_list()
	for k in rows:
		(rows[k] as Control).custom_minimum_size.y = (ROW_H_TIGHT if race else ROW_H_RACE) if compact else (ROW_H_RACE if race else ROW_H)
	var gaps: Array = GAP_H_RACE if race or compact else GAP_H
	if has_node("Column/Gap"):
		($Column/Gap as Control).custom_minimum_size.y = gaps[0]
		($Column/Gap2 as Control).custom_minimum_size.y = gaps[1]
	if race:
		_fix_opp()
		_request_race_check()
		var b_file := driver_has_file(String(pick.driver_b))
		opp_ok = String(pick.driver_b) != "" and opp_runnable(String(pick.driver_b)) and b_file
		var pair_no := Copy.SETUP_PAIR_NO
		rows.driver_b.set_value(name_of.call(catalog.get("drivers", []), pick.driver_b) + ("" if opp_ok else
			(Copy.SETUP_NO_CKPT if not b_file else Copy.SETUP_SENSOR_DIFF))
			+ (pair_no if opp_ok and _race_row_blocked("driver_b") else ""), _opp_drivers().size() > 1)
		rows.car_b.set_value(name_of.call(catalog.get("cars", []), pick.car_b) + (pair_no if _race_row_blocked("car_b") else ""),
			catalog.get("cars", []).size() > 1)
		rows.laps.set_value(Copy.SETUP_LAPS_N % int(pick.laps))
	# (M7-X) 함께 못 달리는 이유: 알림 줄에(이 검사가 쓴 글만 지운다 -- 연결 끊김 같은 다른 알림은 그대로)
	if race_blocked():
		var texts: Array = []
		for r in race_check.get("reasons", []):
			texts.append(String((r as Dictionary).get("text", "")))
		set_message("\n".join(texts))
		_race_msg = true
	elif _race_msg:
		set_message("")
		_race_msg = false
	rows.duration.set_value(Copy.SECONDS_N % int(pick.duration_s))
	var list := _layout_choices()
	if _choice_index(list) < 0 and not _is_list():
		pick.boxes = {"source": "none", "count": int(pick.boxes.get("count", 3))} if list.size() <= 1 else \
			{"source": "random", "seed": 1, "count": int(pick.boxes.get("count", 3))} if list.any(func(c): return c.source == "random") else \
			{"source": "none", "count": 3}
	rows.layout.set_value(_layout_text(), list.size() > 1)
	# (12-01) 배치 상태: 고른 장애물의 크기 줄, 고친 배치면 저장 낱말(덮어쓰기는 바탕이 저장된 배치일 때)
	var sb: Dictionary = placer.selected_box() if placer != null and _placing else {}
	rows.box_size.visible = not sb.is_empty()
	if not sb.is_empty():
		rows.box_size.set_value(BoxPlace.size_text(sb), not placer.presets.is_empty())
	if _save_words != null:
		_save_words.visible = _is_list() and not _prep_on
		Kit.word_button(_save_words, Copy.PLACE_OVERWRITE).visible = String(_base.get("source", "")) == "layout"
	var boxes_on := String(pick.boxes.get("source", "none")) != "none"
	var rm = pick.remove_at_s
	var rm_ok: bool = rm != null and float(rm) > 0.0 and float(rm) < float(pick.duration_s)
	rows.remove.set_value((Copy.SECONDS_N % int(rm)) if rm_ok else Copy.SETUP_NO_REMOVE, boxes_on)
	%Go.disabled = pick.course == "" or pick.driver == "" or not connected or not car_ok or not opp_ok or race_blocked()
	%Go.text = Copy.SETUP_GO_ANYWAY if _confirm_blocked else Copy.SETUP_GO
	# 막힌 출발에 초점이 있으면 초점 띠(흰 채움)가 막힘 모양을 덮어 빈 흰 단추로 보였다 -> 막은 줄로 초점을 옮김
	if %Go.disabled and %Go.has_focus():
		_blocking_row().grab_focus()
	_request_preview()
	pick_changed.emit(pick)


func _request_preview() -> void:
	if _placing:
		return
	var key := JSON.stringify([pick.course, pick.boxes, is_race()])
	if key == _last_preview_key or not connected:
		return
	_last_preview_key = key
	var req := {"course": pick.course, "boxes": pick.boxes.duplicate(), "have": App.get_meta("geom_key", "")}
	if is_race():
		req["rules"] = pick.rules                  # (M7-X) 본선: 미리 보기에 상대 출발선·출발 자리(start_b)
	SimLink.request("preview", req)


func set_connected(on: bool) -> void:
	connected = on
	if on:
		_last_preview_key = ""
		_race_key = ""                             # 다시 붙으면 본선 검사도 다시 묻는다
		_request_layouts()
	_refresh()


# ------------------------------------------------------------------ 출발
func spec() -> Dictionary:
	var learned := _learned()
	var b: Dictionary = pick.boxes.duplicate()
	var out := {"course": pick.course, "driver": pick.driver, "exec": pick.exec if learned else "real",
		"car": pick.car, "rules": pick.rules, "duration_s": pick.duration_s,
		"remove_at_s": pick.remove_at_s if String(b.get("source", "none")) != "none" else null, "boxes": b}
	if _follower_shown():
		out["follower"] = String(pick.follower)
	if is_race():
		out["driver_b"] = pick.driver_b
		out["car_b"] = pick.car_b
		out["laps"] = int(pick.laps)
	for k in DIAG_KEYS:                 # 진단용(화면에 없음): 자동 흐름이 넣은 추종기 설정만 넘긴다
		if pick.has(k):
			out[k] = pick[k]
	return out


## 자동 흐름(시험·캡처)용: 바깥에서 고른 값을 넣는다. 화면 줄과 같은 길로 반영된다.
func apply_spec(d: Dictionary) -> void:
	var course_before := String(pick.course)
	for k in ["course", "driver", "car", "exec", "follower", "physics", "rules", "driver_b", "car_b"]:
		if d.has(k):
			pick[k] = String(d[k])
			if k == "rules":
				_apply_rule_defaults(_rule())
	if d.has("laps"):
		pick.laps = int(d.laps)
	for k in DIAG_KEYS:
		if d.has(k):
			pick[k] = String(d[k])
	if d.has("duration_s"):
		pick.duration_s = float(d.duration_s)
	if d.has("remove_at_s"):
		pick.remove_at_s = d.remove_at_s
	if d.has("boxes"):
		var b: Dictionary = d.boxes
		if String(b.get("source", "")) == "saved":          # M1 구성: 은행 번호 -> 무작위 #(번호 + 1)
			b = {"source": "random", "seed": int(b.get("index", 0)) + 1, "count": int(b.get("count", 3))}
		pick.boxes = b.duplicate()
	if String(pick.course) != course_before:
		_request_layouts()
	_refresh()


## 코스 화면·편집 화면에서 고른 코스·배치를 넣는다.
func choose(course_id: String, layout_id: String = "") -> void:
	if _placing:
		end_placing()
	if course_id != String(pick.course):
		pick.course = course_id
		pick.boxes = {"source": "random", "seed": 1, "count": int(pick.boxes.get("count", 3))}
		_request_layouts()
	if layout_id != "":
		pick.boxes = {"source": "layout", "id": layout_id, "count": int(pick.boxes.get("count", 3))}
	_confirm_blocked = false
	_refresh()


func _on_go() -> void:
	if %Go.disabled or _prep_on:
		return
	if _placing:
		end_placing()                      # 출발 = 배치 상태도 끝(고친 배치는 그대로 이 판에)
	if blocked() and not _confirm_blocked:
		_confirm_blocked = true
		_refresh()
		return
	_confirm_blocked = false
	go_pressed.emit(spec())


func primary_button() -> Button:
	if _prep_on:
		return prep.primary_button() if prep.failed() else null
	return %Go
