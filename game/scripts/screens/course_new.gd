## 새로 만들기(M4): 빈 바닥에서 호스를 그리거나, 무작위 트랙을 뽑아 편집으로 넘긴다.
## 왼쪽 기둥: 시작(자동 생성 | 빈 바닥) / 가로 / 세로 / (자동 생성만) 길이 / 폭 / 헤어핀 → 편집(주 버튼) / 다시 뽑기 · 뒤로.
## 장면 = 위에서 본 바닥과 뽑은 코스(앱이 호스를 바로 그림). 값을 바꾸면 같은 시드로 다시 뽑고, "다시 뽑기"는 시드를 바꾼다.
## 오른쪽 위: 뽑은 코스의 길이·최소 폭·헤어핀(서버가 잰 값).
## (12-01 사용성) 값 줄은 눌러 고른 뒤에만 휠·끌기로 바뀐다(ValueRow). 마우스를 올리기만 하면 아무것도 바뀌지 않는다.
## 뽑는 동안(서버 6~18 s) 주 버튼 자리에 '만드는 중  1 / 3'(WaitMark: 서버 단계 = 무작위 트랙 찾기 · 차가 돌 수 있는지 · 호스 검사,
## 단계 수는 지난번 같은 일의 것, 모르면 값 없이 움직이는 선). 실패 = 그 자리에 까닭 + 다시. 값 줄·뒤로는 그대로 쓸 수 있다.
extends Control

signal back_pressed
signal edit_draft(doc: Dictionary, how: String)

const WIDTHS := [[1.0, 1.6], [1.2, 1.8], [1.4, 2.2], [1.6, 2.6], [2.0, 3.2]]

var world: Node3D
var mode := "gen"                 # gen | blank
var params := {"width_m": 16.0, "height_m": 12.0, "length_m": 50.0, "w_min": 1.4, "w_max": 2.2, "hairpins": 2}
var seed := 1
var gen: Dictionary = {}          # 서버 course_gen 답
var _rows := {}
var _go: Button
var _words: MarginContainer
var _vals := {}
var _due := -1.0
var _waiting := false
var _built := false
var gen_wait: WaitMark
var _gen_out := 0                 # 답을 기다리는 뽑기 요청 수(값을 빨리 바꾸면 여럿: 마지막 답까지 표시)


func _ready() -> void:
	_build()
	SimLink.data_received.connect(_on_data)


func _build() -> void:
	if _built:
		return
	_built = true
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	Kit.veil(self, 0.46)
	Kit.title(self, Copy.COURSES_NEW)
	var col := Kit.column(self, 260, 6)
	for kv in [["mode", Copy.NEW_COURSE_MODE], ["width_m", Copy.NEW_COURSE_W], ["height_m", Copy.NEW_COURSE_H],
		["length_m", Copy.COURSE_LENGTH], ["widths", Copy.NEW_COURSE_WIDTHS], ["hairpins", Copy.NEW_COURSE_HAIRPINS]]:
		var r := Kit.value_row(kv[0], kv[1])
		r.stepped.connect(_on_step)
		r.typed.connect(_on_typed)
		col.add_child(r)
		_rows[kv[0]] = r
	col.add_child(Kit.gap(44))
	_go = Kit.primary(Copy.COURSES_EDIT)
	_go.pressed.connect(_on_go)
	col.add_child(_go)
	col.add_child(Kit.gap(42))
	_words = Kit.words([Copy.NEW_COURSE_REROLL, Copy.BACK])
	col.add_child(_words)
	Kit.word_button(_words, Copy.NEW_COURSE_REROLL).pressed.connect(func(): reroll())
	Kit.word_button(_words, Copy.BACK).pressed.connect(func():
		gen_wait.clear()
		back_pressed.emit())
	_vals = Kit.top_right(self, [[Copy.COURSE_LENGTH, "length"], [Copy.COURSE_MIN_WIDTH, "width"], [Copy.NEW_COURSE_HAIRPINS, "hairpins"]])
	gen_wait = WaitMark.make("course_gen", Vector2.ZERO).attach(_go)
	gen_wait.use_ratio = false
	gen_wait.retry_pressed.connect(func():
		_gen_out = 0
		_request())
	add_child(gen_wait)
	SimLink.request_error.connect(func(op: String, _t: String):
		if op == "course_gen":
			_gen_out = maxi(_gen_out - 1, 0)
			_waiting = _gen_out > 0
			_refresh())
	SimLink.stage_received.connect(func(st: Dictionary):
		if String(st.get("job", "")) == "course_gen" and visible:
			gen_wait.job_stage(st))


func open() -> void:
	_build()
	_refresh()
	_request()


func focus_default() -> void:
	_go.grab_focus()


func primary_button() -> Button:
	return _go


func _refresh() -> void:
	var g := mode == "gen"
	_rows.mode.set_value(Copy.NEW_COURSE_AUTO if g else Copy.NEW_COURSE_BLANK)
	_rows.width_m.set_value("%d m" % int(params.width_m))
	_rows.height_m.set_value("%d m" % int(params.height_m))
	_rows.length_m.set_value("%d m" % int(params.length_m))
	_rows.widths.set_value("%.1f – %.1f m" % [float(params.w_min), float(params.w_max)])
	_rows.hairpins.set_value(str(int(params.hairpins)))
	for k in ["length_m", "widths", "hairpins"]:
		(_rows[k] as Control).visible = g
	Kit.word_button(_words, Copy.NEW_COURSE_REROLL).visible = g
	var st: Dictionary = gen.get("stats", {})
	if g and not st.is_empty() and not _waiting:
		_vals.length.text = "%.1f m" % float(st.get("length_m", 0.0))
		_vals.width.text = "%.2f m" % float(st.get("min_width_m", 0.0))
		_vals.hairpins.text = str(int(st.get("hairpins", 0)))
	else:
		_vals.length.text = "—"
		_vals.width.text = "—"
		_vals.hairpins.text = "—"
	((_vals.length.get_meta("box") as Control).get_parent() as Control).visible = g
	_go.disabled = g and (gen.is_empty() or _waiting)


func _on_step(key: String, d: int) -> void:
	match key:
		"mode":
			mode = "blank" if mode == "gen" else "gen"
		"width_m":
			params.width_m = clampf(float(params.width_m) + 1.0 * d, 6.0, 30.0)
		"height_m":
			params.height_m = clampf(float(params.height_m) + 1.0 * d, 5.0, 30.0)
		"length_m":
			params.length_m = clampf(float(params.length_m) + 5.0 * d, 25.0, 110.0)
		"widths":
			var i := 2
			for k in WIDTHS.size():
				if absf(float(WIDTHS[k][0]) - float(params.w_min)) < 0.01 and absf(float(WIDTHS[k][1]) - float(params.w_max)) < 0.01:
					i = k
			i = clampi(i + d, 0, WIDTHS.size() - 1)
			params.w_min = float(WIDTHS[i][0])
			params.w_max = float(WIDTHS[i][1])
		"hairpins":
			params.hairpins = clampi(int(params.hairpins) + d, 0, 6)
	_changed()


## 자유 입력: 숫자(폭은 "1.2 2.0" 두 수)
func _on_typed(key: String, text: String) -> void:
	var nums: Array = []
	for part in text.replace("–", " ").replace("-", " ").replace("x", " ").split(" ", false):
		if part.is_valid_float():
			nums.append(float(part))
	if nums.is_empty():
		return
	match key:
		"width_m": params.width_m = clampf(nums[0], 6.0, 30.0)
		"height_m": params.height_m = clampf(nums[0], 5.0, 30.0)
		"length_m": params.length_m = clampf(nums[0], 25.0, 110.0)
		"hairpins": params.hairpins = clampi(int(nums[0]), 0, 6)
		"widths":
			if nums.size() >= 2:
				params.w_min = clampf(minf(nums[0], nums[1]), 0.9, 2.6)
				params.w_max = clampf(maxf(nums[0], nums[1]), params.w_min + 0.1, 3.4)
	_changed()


func _changed() -> void:
	_refresh()
	if mode == "gen":
		_due = App.elapsed_s() + 0.5
	else:
		_show_blank()


func reroll() -> void:
	seed += 1
	_request()


func _request() -> void:
	if mode != "gen":
		gen_wait.clear()
		_waiting = false
		_show_blank()
		return
	_waiting = true
	_refresh()
	_gen_out += 1
	gen_wait.begin(Copy.MAKING, ["course_gen"], -1.0, 90.0)
	SimLink.request("course_gen", {"params": params, "seed": seed})


func _process(_dt: float) -> void:
	if visible and _due > 0.0 and App.elapsed_s() >= _due:
		_due = -1.0
		_request()


func _on_data(kind: String, m: Dictionary) -> void:
	if kind != "course_gen":
		return
	_gen_out = maxi(_gen_out - 1, 0)
	if not visible:
		return
	if int(m.get("seed", -1)) != seed:
		return
	if _gen_out > 0:
		return                        # 뒤에 보낸 뽑기가 아직: 그 답을 쓴다
	_waiting = false
	gen_wait.done()
	gen = m
	_show_gen()
	_refresh()
	print("TENTH_COURSE_GEN seed=%d %s" % [seed, JSON.stringify(m.get("stats", {}))])


func _floor_rect() -> Rect2:
	return Rect2(0, 0, float(params.width_m), float(params.height_m))


func _show_blank() -> void:
	if world == null:
		return
	world.build_blank(_floor_rect())
	world.edit_hoses(true, [])
	world.set_camera("plan", true)


func _show_gen() -> void:
	if world == null or gen.is_empty():
		return
	var d: Dictionary = gen.get("doc", {})
	var h := HoseDoc.from_dict(d)
	world.build_blank(h.floor_rect)
	var curves := []
	for i in h.hoses.size():
		curves.append([h.curve(i), float(h.hoses[i].d), bool(h.hoses[i].closed)])
	world.edit_hoses(true, curves)
	var ck: Dictionary = gen.get("check", {})
	if ck.has("lane"):
		world.edit_lane(ck.lane, h.floor_rect)
	world.set_camera("plan", true)


func _on_go() -> void:
	if mode == "gen":
		if gen.is_empty() or _waiting:
			return
		edit_draft.emit((gen.get("doc", {}) as Dictionary).duplicate(true), "generated")
	else:
		edit_draft.emit({"floor": [0.0, 0.0, float(params.width_m), float(params.height_m)], "direction": "ccw", "hoses": []}, "drawn")


func _unhandled_input(ev: InputEvent) -> void:
	if not visible:
		return
	if ev.is_action_pressed("ui_cancel"):
		gen_wait.clear()
		back_pressed.emit()
		get_viewport().set_input_as_handled()
