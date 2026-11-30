## 다시 보기: 서버가 리플레이 기록을 자세 줄로 보내면(replay) 시뮬 없이 재생한다. 주행 HUD와 3D 장면은 생방송과 같은
## 코드로 그린다(이 화면이 상태 프레임을 만들어 넣는다). 조작: Space 재생·멈춤, ←/→ 5 s(Shift 1 s) 앞뒤, C 카메라,
## Esc·뒤로 = 결과. 화면 아래: 진행 줄(지나온 만큼 채움) + 지금 시각 / 전체.
## (12-01 사용성) 마우스만으로: 낱말 "멈춤/재생"·"카메라"·"뒤로", 진행 줄 누르기·끌기 = 그 시각, 진행 줄 위 휠 = 5 s 앞뒤.
## 본선(M7-A, 기록의 cars = 2): 상대 차 줄(이름 + `_b`)로 둘째 차를 만들고 경주 줄(간격)을 상태 프레임의 race로 넣는다.
extends Control

signal back_pressed
signal frame(state: Dictionary)
signal camera_cycle

var data: Dictionary = {}
var t := 0.0
var t0 := 0.0
var t1 := 0.0
var playing := true
var _bar: Control
var _time: Label
var _words: MarginContainer
var _fi := 0
var _box_i := 0
var _ev_i := 0
var _last_emit_t := -1.0
var _last_emit_status := ""


var _built := false


func _ready() -> void:
	_build()


## 부품 만들기(시험이 트리 밖에서 불러도 되게 한 번만)
func _build() -> void:
	if _built:
		return
	_built = true
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	var bottom := VBoxContainer.new()
	bottom.set_anchors_preset(Control.PRESET_BOTTOM_WIDE)
	bottom.offset_top = -110
	bottom.offset_bottom = -40
	bottom.offset_left = 96
	bottom.offset_right = -96
	bottom.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(bottom)
	var h := HBoxContainer.new()
	h.add_theme_constant_override("separation", 40)
	h.mouse_filter = Control.MOUSE_FILTER_IGNORE
	bottom.add_child(h)
	_time = Kit.label("0:00.000 / 0:00.000", &"Cell30")     # 고정폭 숫자(30/700): 지금 시각이 1/1000 s로 흘러도 폭이 그대로
	h.add_child(_time)
	_words = Kit.words([Copy.REPLAY_PAUSE, Copy.REPLAY_CAMERA, Copy.BACK])
	h.add_child(_words)
	Kit.word_button(_words, Copy.REPLAY_PAUSE).pressed.connect(func(): toggle_play())
	Kit.word_button(_words, Copy.REPLAY_CAMERA).pressed.connect(func(): camera_cycle.emit())
	Kit.word_button(_words, Copy.BACK).pressed.connect(func(): back_pressed.emit())
	_bar = Control.new()
	_bar.custom_minimum_size = Vector2(0, 40)
	_bar.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	_bar.mouse_filter = Control.MOUSE_FILTER_STOP
	_bar.draw.connect(_draw_bar)
	_bar.gui_input.connect(_bar_input)
	bottom.add_child(_bar)


func open(d: Dictionary) -> void:
	_build()
	data = d
	var fr: Dictionary = d.get("frames", {})
	var ts: PackedFloat32Array = fr.get("t", PackedFloat32Array())
	t0 = float(ts[0]) if ts.size() > 0 else 0.0
	t1 = float(ts[-1]) if ts.size() > 0 else 0.0
	seek(t0)
	playing = true
	Kit.word_button(_words, Copy.BACK).grab_focus()


func seek(to: float) -> void:
	t = clampf(to, t0, t1)
	_fi = 0
	_box_i = 0
	_ev_i = 0
	_last_emit_t = -1.0
	_last_emit_status = ""
	_emit()


func _process(dt: float) -> void:
	if not visible or data.is_empty():
		return
	if playing:
		t = minf(t + dt, t1)
		if t >= t1:
			playing = false
	_emit()
	_time.text = "%s / %s" % [Fmt.clock(t - t0), Fmt.clock(t1 - t0)]
	var pb := Kit.word_button(_words, Copy.REPLAY_PAUSE)
	if pb != null:
		pb.text = Copy.REPLAY_PAUSE if playing else Copy.REPLAY_PLAY
	_bar.queue_redraw()


func toggle_play() -> void:
	if t >= t1:
		seek(t0)
	playing = not playing


func _emit() -> void:
	var fr: Dictionary = data.get("frames", {})
	var ts: PackedFloat32Array = fr.get("t", PackedFloat32Array())
	if ts.is_empty():
		return
	while _fi + 1 < ts.size() and float(ts[_fi + 1]) <= t:
		_fi += 1
	while _fi > 0 and float(ts[_fi]) > t:
		_fi -= 1
	var i := _fi
	var g := func(k: String) -> float:
		var a: PackedFloat32Array = fr.get(k, PackedFloat32Array())
		return float(a[i]) if i < a.size() else 0.0
	var nanv := func(v: float) -> Variant: return null if is_nan(v) else v
	var car := {"id": 0, "x": g.call("x"), "y": g.call("y"), "yaw": g.call("yaw"), "v": g.call("v"), "vy": g.call("vy"),
		"steer": g.call("steer"), "cmd_steer": g.call("cmd_steer"), "cmd_v": g.call("cmd_v"), "lap": int(g.call("lap")),
		"lap_t": nanv.call(g.call("lap_t")), "best_lap": nanv.call(g.call("best_lap")),
		"clean_streak": int(g.call("clean_streak")), "best_streak": int(g.call("best_streak")),
		"contact": g.call("contact") > 0.5,
		# 바퀴·차체(M3 이후 기록에만 있음; 없으면 null -> 차 그림이 차 속도로 굴리고 수평으로 둔다)
		"roll": nanv.call(g.call("roll")) if fr.has("roll") else null,
		"pitch": nanv.call(g.call("pitch")) if fr.has("pitch") else null,
		"wf": nanv.call(g.call("wf")) if fr.has("wf") else null,
		"wr": nanv.call(g.call("wr")) if fr.has("wr") else null}
	# 상자: 이 시각까지 마지막으로 바뀐 자세
	var bt: Array = data.get("boxes_track", [])
	var poses: Array = []
	for k in bt.size():
		if float(bt[k][0]) <= float(ts[i]) + 1e-6:
			poses = bt[k][1]
		else:
			break
	var sess: Dictionary = data.get("session", {})
	var cars: Array = [car]
	var race := {}
	if int(data.get("cars", 1)) == 2:
		var gb := func(k: String) -> float:
			var a: PackedFloat32Array = fr.get(k + "_b", PackedFloat32Array())
			return float(a[i]) if i < a.size() else NAN
		var target := int(sess.get("laps_target", 0))
		car["last_lap"] = nanv.call(g.call("last_lap")) if fr.has("last_lap") else null
		car["of"] = target
		var car_b := {"id": 1, "x": gb.call("x"), "y": gb.call("y"), "yaw": gb.call("yaw"), "v": gb.call("v"),
			"vy": gb.call("vy"), "steer": gb.call("steer"), "cmd_steer": gb.call("cmd_steer"), "cmd_v": gb.call("cmd_v"),
			"lap": int(gb.call("lap")) if not is_nan(gb.call("lap")) else 0, "lap_t": nanv.call(gb.call("lap_t")),
			"best_lap": nanv.call(gb.call("best_lap")), "last_lap": nanv.call(gb.call("last_lap")),
			"contact": gb.call("contact") > 0.5, "roll": nanv.call(gb.call("roll")), "pitch": nanv.call(gb.call("pitch")),
			"wf": nanv.call(gb.call("wf")), "wr": nanv.call(gb.call("wr")), "of": target}
		cars.append(car_b)
		var gm: float = g.call("gap_m") if fr.has("gap_m") else NAN
		race = {"laps_target": target, "gap_m": nanv.call(gm)}
	var st := {"t": float(ts[i]), "status": "running" if playing else "paused", "cars": cars, "scans": [],
		"t_left": g.call("t_left"), "duration_s": float(sess.get("duration_s", t1)), "boxes": poses,
		"boxes_on": not poses.is_empty(), "alive": _alive(poses), "plan": _plan_at(fr, i)}
	if not race.is_empty():
		st["race"] = race
	# 새 기록 줄이거나 재생·멈춤이 바뀌면 보낸다(멈춤도 알려야 HUD 시계·차가 그 줄에 선다)
	if absf(float(ts[i]) - _last_emit_t) > 1e-6 or String(st.status) != _last_emit_status:
		_last_emit_t = float(ts[i])
		_last_emit_status = String(st.status)
		frame.emit(st)


## 그 프레임의 드라이버 궤적(기록에 있으면): 한 줄로 온 n × W 에서 W개를 잘라 NaN(채운 칸)을 뺀다
func _plan_at(fr: Dictionary, i: int) -> Variant:
	var w := int(data.get("plan_w", 0))
	var all: PackedFloat32Array = fr.get("plan", PackedFloat32Array())
	if w <= 0 or all.size() < (i + 1) * w:
		return null
	var out := PackedFloat32Array()
	for k in range(i * w, (i + 1) * w):
		if is_nan(all[k]):
			break
		out.append(all[k])
	return out if out.size() >= 6 else null


func _alive(poses: Array) -> Array:
	var n: int = (data.get("session", {}) as Dictionary).get("boxes", []).size()
	var out: Array = []
	out.resize(n)
	out.fill(false)
	for p in poses:
		if int(p[0]) < n:
			out[int(p[0])] = true
	return out


func _draw_bar() -> void:
	var w := _bar.size.x
	var y := _bar.size.y * 0.5
	var f := (t - t0) / maxf(t1 - t0, 1e-6)
	_bar.draw_line(Vector2(0, y), Vector2(w, y), Color(Look.WHITE, 0.3), 3.0)
	_bar.draw_line(Vector2(0, y), Vector2(w * f, y), Look.WHITE, 3.0)
	_bar.draw_circle(Vector2(w * f, y), 8.0, Look.WHITE)


func _bar_input(ev: InputEvent) -> void:
	if ev is InputEventMouseButton and (ev as InputEventMouseButton).pressed and (ev as InputEventMouseButton).button_index == MOUSE_BUTTON_LEFT:
		seek(t0 + (t1 - t0) * clampf((ev as InputEventMouseButton).position.x / maxf(_bar.size.x, 1.0), 0.0, 1.0))
	elif ev is InputEventMouseMotion and ((ev as InputEventMouseMotion).button_mask & MOUSE_BUTTON_MASK_LEFT) != 0:
		seek(t0 + (t1 - t0) * clampf((ev as InputEventMouseMotion).position.x / maxf(_bar.size.x, 1.0), 0.0, 1.0))
	elif ev is InputEventMouseButton and (ev as InputEventMouseButton).pressed and \
			(ev as InputEventMouseButton).button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN]:
		seek(t + (5.0 if (ev as InputEventMouseButton).button_index == MOUSE_BUTTON_WHEEL_DOWN else -5.0))
		_bar.accept_event()


func _unhandled_input(ev: InputEvent) -> void:
	if not visible:
		return
	var step := 1.0 if Input.is_key_pressed(KEY_SHIFT) else 5.0
	if ev.is_action_pressed("race_toggle") or ev.is_action_pressed("ui_primary"):
		toggle_play()
	elif ev.is_action_pressed("ui_left"):
		seek(t - step)
	elif ev.is_action_pressed("ui_right"):
		seek(t + step)
	elif ev.is_action_pressed("camera_next"):
		camera_cycle.emit()
	elif ev.is_action_pressed("ui_cancel"):
		back_pressed.emit()
	else:
		return
	get_viewport().set_input_as_handled()
