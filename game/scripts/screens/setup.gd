## 레이스 준비(round3 02): 코스 / 드라이버 / 방식 / 시간 / 상자 / 상자 치움 → 출발. 값 줄에서 좌우로 바꾸면 장면이 바로 바뀐다.
## 상자 = 사람이 붙인 배치 이름(코스 편집에서 저장) 또는 "무작위 #번호" 또는 "없음". 막힌 배치를 고르면 값에 "막힘"이
## 붙고, 출발을 한 번 더 눌러야 출발한다(한 번 확인). 실행 = 실차 방식 | 이상 실행(PM 11-29: 진단에 쓰는 전환이라 둔다,
## 고른 값은 Prefs에 남는다. 기준선 드라이버는 직접 명령이라 바꿀 수 없음). 물리 프로필(기본)은 차고가 생길 때까지 기본값.
extends Control

signal go_pressed(spec: Dictionary)
signal back_pressed
signal pick_changed(pick: Dictionary)

const ROW := preload("res://scenes/ui/value_row.tscn")
const ROW_KEYS := [["course", "코스"], ["driver", "드라이버"], ["exec", "실행"], ["rules", "방식"], ["duration", "시간"],
	["layout", "상자"], ["remove", "상자 치움"]]
const RANDOM_MAX := 64

var catalog: Dictionary = {}
var pick := {
	"course": "", "driver": "", "exec": "real", "physics": "", "rules": "",
	"duration_s": 90.0, "remove_at_s": 50.0,
	"boxes": {"source": "random", "seed": 1, "count": 3},
}
var layouts := {}                 # 코스 id -> layouts 메시지
var rows := {}
var connected := false
var _last_preview_key := ""
var _confirm_blocked := false


func _ready() -> void:
	%Go.pressed.connect(_on_go)
	%Back.pressed.connect(func(): back_pressed.emit())
	for b in [%Go, %Back]:
		var btn: Button = b
		btn.mouse_entered.connect(func(): if not btn.disabled: btn.grab_focus())
	SimLink.data_received.connect(_on_data)
	_build_rows()


func _build_rows() -> void:
	if not rows.is_empty():
		return
	for kv in ROW_KEYS:
		var r: ValueRow = ROW.instantiate()
		%Rows.add_child(r)
		r.setup(kv[0], kv[1])
		r.stepped.connect(_on_step)
		r.pressed.connect(func(): _on_step(kv[0], 1))
		rows[kv[0]] = r


func set_message(text: String) -> void:
	%Message.text = text


func focus_default() -> void:
	%Go.grab_focus()


# ------------------------------------------------------------------ 목록
func bind_catalog(cat: Dictionary) -> void:
	_build_rows()
	catalog = cat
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
	var saved_exec := String(Prefs.get_value("exec", ""))
	if saved_exec in _ids(cat.get("execs", [])):
		pick.exec = saved_exec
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


func _rules_list() -> Array:
	return catalog.get("rules", []).filter(func(r): return bool(r.get("available", true)) and r.get("format") == "qualifier")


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


# ------------------------------------------------------------------ 줄 값
func _course() -> Dictionary:
	return _find(catalog.get("courses", []), String(pick.course))


func _rule() -> Dictionary:
	return _find(_rules_list(), String(pick.rules))


func _learned() -> bool:
	return String(_find(catalog.get("drivers", []), String(pick.driver)).get("kind", "learned")) == "learned"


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
	var b: Dictionary = pick.boxes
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
	match key:
		"course":
			pick.course = _cycle(_ids(catalog.get("courses", [])), String(pick.course), d)
			pick.boxes = {"source": "random", "seed": 1, "count": int(pick.boxes.get("count", 3))}
			_request_layouts()
		"driver":
			pick.driver = _cycle(_ids(catalog.get("drivers", []), true), String(pick.driver), d)
		"exec":
			if _learned():
				pick.exec = _cycle(_ids(catalog.get("execs", [])), String(pick.exec), d)
				Prefs.set_value("exec", pick.exec)
		"rules":
			pick.rules = _cycle(_ids(_rules_list()), String(pick.rules), d)
			_apply_rule_defaults(_rule())
		"duration":
			var durs: Array = _rule().get("duration_s", {}).get("choices", [pick.duration_s])
			pick.duration_s = float(_cycle(durs.map(func(v): return int(v)), int(pick.duration_s), d))
		"layout":
			var list := _layout_choices()
			var i := _choice_index(list)
			var c: Dictionary = list[(maxi(i, 0) + d + list.size()) % list.size()] if i >= 0 else list[0]
			var cnt := int(pick.boxes.get("count", 3))
			pick.boxes = c.duplicate()
			pick.boxes.erase("name")
			pick.boxes.erase("status")
			pick.boxes["count"] = maxi(cnt, 1)
		"remove":
			var cur := int(pick.remove_at_s) if pick.remove_at_s != null and float(pick.remove_at_s) > 0.0 else -1
			var v := int(_cycle(_remove_choices(), cur, d))
			pick.remove_at_s = float(v) if v > 0 else null
	_confirm_blocked = false
	_refresh()


func _rule_name(r: Dictionary) -> String:
	var short := String(r.get("short", r.get("name", "—")))
	var same := _rules_list().filter(func(x): return String(x.get("short", "")) == short).size()
	return short if same <= 1 else String(r.get("name", short))


func _layout_text() -> String:
	var b: Dictionary = pick.boxes
	match String(b.get("source", "none")):
		"layout":
			var lm: Dictionary = layouts.get(String(pick.course), {})
			for it in lm.get("items", []):
				if String(it.id) == String(b.get("id", "")):
					return String(it.name) + (" · 막힘" if String(it.get("status", "ok")) == "blocked" else "")
			return "—"
		"random":
			return "무작위 #%d" % int(b.get("seed", 1))
	return "없음"


func blocked() -> bool:
	var b: Dictionary = pick.boxes
	if String(b.get("source", "")) != "layout":
		return false
	for it in layouts.get(String(pick.course), {}).get("items", []):
		if String(it.id) == String(b.get("id", "")):
			return String(it.get("status", "ok")) == "blocked"
	return false


func _refresh() -> void:
	if catalog.is_empty():
		return
	var name_of := func(items: Array, ident: String) -> String:
		return String(_find(items, ident).get("name", "—"))
	rows.course.set_value(name_of.call(catalog.get("courses", []), pick.course))
	rows.driver.set_value(name_of.call(catalog.get("drivers", []), pick.driver))
	var learned := _learned()
	rows.exec.set_value(name_of.call(catalog.get("execs", []), pick.exec if learned else "real"), learned)
	rows.rules.set_value(_rule_name(_rule()), _rules_list().size() > 1)
	rows.duration.set_value("%d초" % int(pick.duration_s))
	var list := _layout_choices()
	if _choice_index(list) < 0:
		pick.boxes = {"source": "none", "count": int(pick.boxes.get("count", 3))} if list.size() <= 1 else \
			{"source": "random", "seed": 1, "count": int(pick.boxes.get("count", 3))} if list.any(func(c): return c.source == "random") else \
			{"source": "none", "count": 3}
	rows.layout.set_value(_layout_text(), list.size() > 1)
	var boxes_on := String(pick.boxes.get("source", "none")) != "none"
	var rm = pick.remove_at_s
	var rm_ok: bool = rm != null and float(rm) > 0.0 and float(rm) < float(pick.duration_s)
	rows.remove.set_value(("%d초" % int(rm)) if rm_ok else "치우지 않음", boxes_on)
	%Go.disabled = pick.course == "" or pick.driver == "" or not connected
	%Go.text = "그래도 출발" if _confirm_blocked else "출발"
	_request_preview()
	pick_changed.emit(pick)


func _request_preview() -> void:
	var key := JSON.stringify([pick.course, pick.boxes])
	if key == _last_preview_key or not connected:
		return
	_last_preview_key = key
	SimLink.request("preview", {"course": pick.course, "boxes": pick.boxes.duplicate(), "have": App.get_meta("geom_key", "")})


func set_connected(on: bool) -> void:
	connected = on
	if on:
		_last_preview_key = ""
		_request_layouts()
	_refresh()


# ------------------------------------------------------------------ 출발
func spec() -> Dictionary:
	var learned := _learned()
	var b: Dictionary = pick.boxes.duplicate()
	return {"course": pick.course, "driver": pick.driver, "exec": pick.exec if learned else "real",
		"physics": pick.physics, "rules": pick.rules, "duration_s": pick.duration_s,
		"remove_at_s": pick.remove_at_s if String(b.get("source", "none")) != "none" else null, "boxes": b}


## 자동 흐름(시험·캡처)용: 바깥에서 고른 값을 넣는다. 화면 줄과 같은 길로 반영된다.
func apply_spec(d: Dictionary) -> void:
	var course_before := String(pick.course)
	for k in ["course", "driver", "exec", "physics", "rules"]:
		if d.has(k):
			pick[k] = String(d[k])
			if k == "rules":
				_apply_rule_defaults(_rule())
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
	if course_id != String(pick.course):
		pick.course = course_id
		pick.boxes = {"source": "random", "seed": 1, "count": int(pick.boxes.get("count", 3))}
		_request_layouts()
	if layout_id != "":
		pick.boxes = {"source": "layout", "id": layout_id, "count": int(pick.boxes.get("count", 3))}
	_confirm_blocked = false
	_refresh()


func _on_go() -> void:
	if %Go.disabled:
		return
	if blocked() and not _confirm_blocked:
		_confirm_blocked = true
		_refresh()
		return
	_confirm_blocked = false
	go_pressed.emit(spec())


func primary_button() -> Button:
	return %Go
