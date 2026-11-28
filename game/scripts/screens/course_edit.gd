## 코스 편집(round3 14): 위에서 본 코스 위에 상자를 놓고·끌어 옮기고·돌리고·크기를 바꾸고·지운다. 출발선도 옮긴다.
## 왼쪽 기둥: 코스 이름 / 배치(저장된 배치 고르기) / 도구(호스·상자·출발선) — 상자를 고르면 도구 대신 그 상자의 줄
## (크기·가로·세로·높이·방향·놓임·치움) / 재는 값 / 시험 주행 / 저장·복제·삭제·뒤로.
## 오른쪽 위: 상자 수, 가장 좁은 틈, 상태(통과 | 막힘). 막힌 상자는 장면에서 흰 고리.
## 조작
##   마우스: 빈 곳 누름 = 상자 놓기(도구 상자) 또는 출발선 옮기기(도구 출발선) / 상자 누름 = 고르기 / 끌기 = 옮기기 /
##           오른쪽 끌기·Shift+휠 = 돌리기 / 휠 = 고른 줄 값 / Delete = 지우기 / Esc = 고름 풀기
##   키보드·게임패드: 도구에서 확인 = 지도로 들어감(십자 표시). 방향키·왼쪽 스틱 = 움직임, 확인(Ⓐ) = 놓기·고르기,
##           Q/E·LB/RB = 돌리기, Delete·Ⓧ = 지우기, 뒤로(Esc·Ⓑ) = 기둥으로. 출발선 도구에서는 방향키가 출발선을 코스를 따라 옮긴다.
extends Control

signal back_pressed
signal test_drive(course_id: String, layout_id: String)
signal boxes_changed(boxes: Array)
signal start_changed(start: Dictionary)

const STEP_MOVE := 0.05
const STEP_ROT := deg_to_rad(15.0)
const OFF_CHOICES := ["rule", 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 90.0, 120.0, "never"]
const ON_CHOICES := [0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]

var world: Node3D
var course: Dictionary = {}
var view: Dictionary = {}               # 서버 미리 보기(기하·출발선·중심선·재는 값)
var _rev_btn: Button
var layouts: Dictionary = {}            # 서버 layouts 메시지
var doc: Dictionary = {"id": "", "name": "", "boxes": []}
var check: Dictionary = {}
var start_xy := Vector2.ZERO
var start_dirty := false
var dirty := false
var sel := -1
var tool := "box"
var rule_remove := 50.0
var last_size := {"w": 0.29, "d": 0.23, "h": 0.30}
var in_map := false
var cursor := Vector2.ZERO               # 시뮬 좌표
var grabbed := false
var _drag := -1
var _drag_off := Vector2.ZERO
var _rot_drag := false
var _drag_start := false
var _check_due := -1.0
var _check_seq := 0
var _delete_armed := 0.0
var _naming := false

var _title: Label
var _name_edit: LineEdit
var _layout_row: ValueRow
var _tools: Array = []
var _tool_box: VBoxContainer
var _box_box: VBoxContainer
var _rows := {}
var _measures: HBoxContainer
var _len_l: Label
var _wid_l: Label
var _go: Button
var _words: MarginContainer
var _del_btn: Button
var _status := {}
var _overlay: Control
var _map: Control


var _built := false


func _ready() -> void:
	_build()


## 부품 만들기(시험이 트리 밖에서 불러도 되게 한 번만)
func _build() -> void:
	if _built:
		return
	_built = true
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	_map = Control.new()
	_map.set_anchors_preset(Control.PRESET_FULL_RECT)
	_map.offset_left = 700
	_map.mouse_filter = Control.MOUSE_FILTER_STOP
	_map.focus_mode = Control.FOCUS_NONE
	_map.gui_input.connect(_map_input)
	add_child(_map)
	_overlay = Control.new()
	_overlay.set_anchors_preset(Control.PRESET_FULL_RECT)
	_overlay.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_overlay.draw.connect(_draw_overlay)
	add_child(_overlay)
	Kit.veil(self, 0.42)
	_title = Kit.title(self, "")
	_name_edit = LineEdit.new()
	_name_edit.position = Vector2(Kit.TEXT_X - 12, Kit.TITLE_Y)
	_name_edit.size = Vector2(620, 90)
	_name_edit.add_theme_font_override("font", Look.font(800))
	_name_edit.add_theme_font_size_override("font_size", 56)
	_name_edit.max_length = 40
	var ne := StyleBoxFlat.new()
	ne.bg_color = Color(0, 0, 0, 0)
	ne.border_color = Look.WHITE
	ne.border_width_bottom = 3
	ne.content_margin_left = 12
	for k in ["normal", "focus", "read_only"]:
		_name_edit.add_theme_stylebox_override(k, ne)
	_name_edit.add_theme_color_override("font_color", Look.WHITE)
	_name_edit.add_theme_color_override("selection_color", Color(Look.WHITE, 0.25))
	_name_edit.visible = false
	_name_edit.text_submitted.connect(func(t): _finish_naming(t))
	add_child(_name_edit)
	var col := Kit.column(self, 236, 6)
	_layout_row = Kit.value_row("layout", "배치")
	_layout_row.stepped.connect(func(_k, d): _cycle_layout(d))
	col.add_child(_layout_row)
	_tool_box = VBoxContainer.new()
	_tool_box.add_theme_constant_override("separation", 0)
	col.add_child(_tool_box)
	for t in [["hose", "호스"], ["box", "상자"], ["start", "출발선"]]:
		var b := Kit.word(t[1], 92)
		b.add_theme_font_size_override("font_size", 52)
		b.set_meta("tool", t[0])
		b.disabled = t[0] == "hose"            # 벽(호스) 편집은 이번 범위 밖
		b.pressed.connect(func(): _pick_tool(String(t[0]), true))
		b.mouse_entered.connect(func(): if not b.disabled: b.grab_focus())
		_tool_box.add_child(b)
		_tools.append(b)
	# 방향 뒤집기(11-29 PM: 일부 코스는 주행 방향 근거가 없음): 출발선 옆. 누르면 바로 코스 파일에 반영(서버가 지도 이름에 ~rev)
	_rev_btn = Kit.word("방향 뒤집기", 92)
	_rev_btn.add_theme_font_size_override("font_size", 52)
	_rev_btn.pressed.connect(func(): SimLink.request("course_reverse", {"course": String(course.get("id", ""))}))
	_rev_btn.mouse_entered.connect(func(): _rev_btn.grab_focus())
	_tool_box.add_child(_rev_btn)
	_tools.append(_rev_btn)
	Kit.fit_words(_tools)
	_tools.erase(_rev_btn)
	_box_box = VBoxContainer.new()
	_box_box.add_theme_constant_override("separation", 4)
	_box_box.visible = false
	col.add_child(_box_box)
	for kv in [["size", "크기"], ["w", "가로"], ["d", "세로"], ["h", "높이"], ["yaw", "방향"], ["on", "놓임"], ["off", "치움"]]:
		var r := Kit.value_row(kv[0], kv[1])
		r.custom_minimum_size.y = 72
		r.stepped.connect(_on_box_step)
		r.typed.connect(_on_box_typed)
		r.pressed.connect(func(): _on_box_step(String(kv[0]), 1))      # 확인 = 다음 값(SPEC §4-3)
		_box_box.add_child(r)
		_rows[kv[0]] = r
	col.add_child(Kit.gap(24))
	_measures = HBoxContainer.new()
	_measures.add_theme_constant_override("separation", 64)
	var pad := Control.new()
	pad.custom_minimum_size = Vector2(Kit.TEXT_X - Kit.COL_X - 64, 0)
	_measures.add_child(pad)
	var a := Kit.stat("길이", &"Measure", &"Label22")
	var b2 := Kit.stat("최소 폭", &"Measure", &"Label22")
	_len_l = a[1]
	_wid_l = b2[1]
	_measures.add_child(a[0])
	_measures.add_child(b2[0])
	col.add_child(_measures)
	col.add_child(Kit.gap(44))
	_go = Kit.primary("시험 주행")
	_go.mouse_entered.connect(func(): _go.grab_focus())
	_go.pressed.connect(_on_go)
	col.add_child(_go)
	col.add_child(Kit.gap(42))
	_words = Kit.words(["저장", "복제", "삭제", "뒤로"])
	col.add_child(_words)
	Kit.word_button(_words, "저장").pressed.connect(_on_save)
	Kit.word_button(_words, "복제").pressed.connect(_on_copy)
	_del_btn = Kit.word_button(_words, "삭제")
	_del_btn.pressed.connect(_on_delete)
	Kit.word_button(_words, "뒤로").pressed.connect(func(): _back())
	_status = Kit.top_right(self, [["상자", "n"], ["좁은 틈", "gap"], ["상태", "state"]])
	SimLink.data_received.connect(_on_data)


# ------------------------------------------------------------------ 열기
func open(p_course: Dictionary, p_rule_remove: float, layout_id: String = "") -> void:
	_build()
	course = p_course
	rule_remove = p_rule_remove
	_title.text = String(course.get("name", ""))
	doc = {"id": "", "name": "", "boxes": []}
	check = {}
	sel = -1
	dirty = false
	start_dirty = false
	in_map = false
	_pick_tool("box", false)
	SimLink.request("layouts", {"course": String(course.id)})
	if layout_id != "":
		SimLink.request("layout_get", {"course": String(course.id), "id": layout_id})
	_refresh()


func bind_view(pv: Dictionary) -> void:
	if String(pv.get("course", "")) != String(course.get("id", "")):
		return
	view = pv if pv.has("centerline") else _merge_view(pv)
	var st: Dictionary = pv.get("start", {})
	if not start_dirty and not st.is_empty():
		start_xy = Vector2(float(st.x), float(st.y))
	var s: Dictionary = pv.get("stats", {})
	_len_l.text = "%.1f m" % float(s.get("length_m", 0.0)) if not s.is_empty() else "—"
	_wid_l.text = "%.2f m" % float(s.get("min_width_m", 0.0)) if not s.is_empty() else "—"
	if cursor == Vector2.ZERO:
		var b: Array = pv.get("bounds", [0, 0, 1, 1])
		cursor = Vector2((float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5)
	_overlay.queue_redraw()


func _merge_view(pv: Dictionary) -> Dictionary:
	var v := view.duplicate()
	for k in pv:
		v[k] = pv[k]
	return v


func focus_default() -> void:
	for b in _tools:
		if String(b.get_meta("tool")) == tool:
			b.grab_focus()
			return


# ------------------------------------------------------------------ 서버 답
func _on_data(kind: String, m: Dictionary) -> void:
	if not visible or String(m.get("course", "")) != String(course.get("id", "")):
		return
	match kind:
		"layouts":
			layouts = m
			if doc.id != "" and not _ids().has(String(doc.id)):
				doc = {"id": "", "name": "", "boxes": []}
			_refresh()
		"layout":
			var lay: Dictionary = m.get("layout", {})
			doc = {"id": String(lay.get("id", "")), "name": String(lay.get("name", "")), "boxes": lay.get("boxes", []).duplicate(true)}
			check = m.get("check", {})
			dirty = false
			sel = -1
			_refresh()
			boxes_changed.emit(doc.boxes)
			if bool(m.get("saved", false)):
				start_dirty = false
				print("TENTH_LAYOUT_SAVED %s %d %s" % [doc.id, doc.boxes.size(), String(check.get("status", ""))])
				on_saved_for_go()
		"check":
			if int(m.get("seq", -1)) == _check_seq:
				check = m.get("check", {})
				_refresh_status()
				_overlay.queue_redraw()


func _ids() -> Array:
	return layouts.get("items", []).map(func(it): return String(it.id))


# ------------------------------------------------------------------ 줄 값
func _refresh() -> void:
	if course.is_empty():
		return
	_layout_row.set_value(String(doc.name) if String(doc.name) != "" else "새 배치", true)
	var has_sel: bool = sel >= 0 and sel < doc.boxes.size()
	_box_box.visible = has_sel
	_tool_box.visible = not has_sel
	_measures.visible = not has_sel
	if has_sel:
		var b: Dictionary = doc.boxes[sel]
		_rows.size.set_value(_size_text(b))
		_rows.w.set_value("%.2f m" % float(b.w))
		_rows.d.set_value("%.2f m" % float(b.d))
		_rows.h.set_value("%.2f m" % float(b.h))
		var deg: int = int(round(rad_to_deg(wrapf(float(b.yaw), 0.0, TAU))))
		_rows.yaw.set_value("%d°" % (deg % 360))
		_rows.on.set_value("%d초" % int(b.get("on", 0.0)))
		var off = b.get("off", "rule")
		var off_text := ""
		if str(off) == "rule":
			off_text = "%d초" % int(rule_remove) if rule_remove > 0.0 else "치우지 않음"
		elif str(off) == "never":
			off_text = "치우지 않음"
		else:
			off_text = "%d초" % int(float(off))
		_rows.off.set_value(off_text)
	_del_btn.disabled = String(doc.id) == ""
	Kit.word_button(_words, "복제").disabled = String(doc.id) == ""
	_refresh_status()
	_overlay.queue_redraw()


func _size_text(b: Dictionary) -> String:
	return "%.2f × %.2f m" % [float(b.w), float(b.d)]


func _refresh_status() -> void:
	_status.n.text = str(doc.boxes.size())
	var gap = check.get("min_gap_m")
	_status.gap.text = ("%.2f m" % float(gap)) if gap != null else "—"
	var st := String(check.get("status", ""))
	_status.state.text = "막힘" if st == "blocked" else ("통과" if doc.boxes.size() > 0 and st == "ok" else "—")


func _cycle_layout(d: int) -> void:
	var ids: Array = [""] + _ids()
	var i: int = ids.find(String(doc.id))
	i = (maxi(i, 0) + d + ids.size()) % ids.size()
	if String(ids[i]) == "":
		doc = {"id": "", "name": "", "boxes": []}
		check = {}
		sel = -1
		dirty = false
		_refresh()
		boxes_changed.emit(doc.boxes)
	else:
		SimLink.request("layout_get", {"course": String(course.id), "id": String(ids[i])})


func _pick_tool(t: String, enter_map: bool) -> void:
	if t == "hose":
		return
	tool = t
	for b in _tools:
		b.set_meta("on", String(b.get_meta("tool")) == t)
	if enter_map:
		_enter_map()
	_overlay.queue_redraw()


func _presets() -> Array:
	return layouts.get("presets", [])


func _on_box_step(key: String, d: int) -> void:
	if sel < 0 or sel >= doc.boxes.size():
		return
	var b: Dictionary = doc.boxes[sel]
	var lim: Dictionary = layouts.get("limits", {"w": [0.1, 0.45], "d": [0.1, 0.45], "h": [0.1, 0.4]})
	match key:
		"size":
			var ps: Array = _presets()
			if ps.is_empty():
				return
			var i := -1
			for k in ps.size():
				if absf(float(ps[k].w) - float(b.w)) < 0.004 and absf(float(ps[k].d) - float(b.d)) < 0.004 and absf(float(ps[k].h) - float(b.h)) < 0.004:
					i = k
			i = (i + d + ps.size()) % ps.size() if i >= 0 else (0 if d > 0 else ps.size() - 1)
			b.w = float(ps[i].w)
			b.d = float(ps[i].d)
			b.h = float(ps[i].h)
		"w", "d", "h":
			var l: Array = lim.get(key, [0.1, 0.45])
			b[key] = clampf(snappedf(float(b[key]) + 0.01 * d, 0.01), float(l[0]), float(l[1]))
		"yaw":
			b.yaw = wrapf(float(b.yaw) + STEP_ROT * d, -PI, PI)
		"on":
			var i: int = ON_CHOICES.find(float(b.get("on", 0.0)))
			b.on = ON_CHOICES[(maxi(i, 0) + d + ON_CHOICES.size()) % ON_CHOICES.size()]
		"off":
			var cur = b.get("off", "rule")
			var i := -1
			for k in OFF_CHOICES.size():
				if typeof(OFF_CHOICES[k]) == typeof(cur) and OFF_CHOICES[k] == cur:
					i = k
				elif typeof(cur) in [TYPE_FLOAT, TYPE_INT] and typeof(OFF_CHOICES[k]) == TYPE_FLOAT and absf(float(cur) - float(OFF_CHOICES[k])) < 1e-3:
					i = k
			b.off = OFF_CHOICES[(maxi(i, 0) + d + OFF_CHOICES.size()) % OFF_CHOICES.size()]
	last_size = {"w": b.w, "d": b.d, "h": b.h}
	_changed()


## 자유 입력: 크기·가로·세로·높이 줄에서 숫자를 쳐 넣고 Enter(크기 줄은 "가로 세로 높이" 세 수)
func _on_box_typed(key: String, text: String) -> void:
	if sel < 0 or sel >= doc.boxes.size():
		return
	var b: Dictionary = doc.boxes[sel]
	var lim: Dictionary = layouts.get("limits", {"w": [0.1, 0.45], "d": [0.1, 0.45], "h": [0.1, 0.4]})
	var nums: Array = []
	for part in text.replace("×", " ").replace("x", " ").replace(",", " ").split(" ", false):
		if part.is_valid_float():
			nums.append(float(part))
	var keys: Array = ["w", "d", "h"] if key == "size" else ([key] if key in ["w", "d", "h"] else [])
	if key == "yaw" and nums.size() > 0:
		b.yaw = wrapf(deg_to_rad(float(nums[0])), -PI, PI)
	elif key == "on" and nums.size() > 0:
		b.on = maxf(0.0, float(nums[0]))
	elif key == "off" and nums.size() > 0:
		b.off = maxf(0.0, float(nums[0]))
	for i in mini(keys.size(), nums.size()):
		var v := float(nums[i])
		if v > 2.0:
			v /= 100.0                      # cm로 쳤으면 m로
		var l: Array = lim.get(keys[i], [0.1, 0.45])
		b[keys[i]] = clampf(snappedf(v, 0.005), float(l[0]), float(l[1]))
	last_size = {"w": b.w, "d": b.d, "h": b.h}
	_changed()


func _changed() -> void:
	dirty = true
	_refresh()
	boxes_changed.emit(doc.boxes)
	_check_due = App.elapsed_s() + 0.25


func _request_check() -> void:
	_check_seq += 1
	var m := {"course": String(course.id), "boxes": doc.boxes, "seq": _check_seq}
	if start_dirty:
		m["start"] = {"x": start_xy.x, "y": start_xy.y}
	SimLink.request("layout_check", m)


# ------------------------------------------------------------------ 상자 고치기
func add_box(at: Vector2) -> int:
	if doc.boxes.size() >= int(layouts.get("max_boxes", 18)):
		return -1
	var b := {"x": at.x, "y": at.y, "yaw": _lane_yaw(at), "w": float(last_size.w), "d": float(last_size.d),
		"h": float(last_size.h), "on": 0.0, "off": "rule"}
	doc.boxes.append(b)
	sel = doc.boxes.size() - 1
	_changed()
	return sel


func delete_selected() -> void:
	if sel >= 0 and sel < doc.boxes.size():
		doc.boxes.remove_at(sel)
		sel = -1
		grabbed = false
		_changed()


func move_selected(to: Vector2) -> void:
	if sel >= 0 and sel < doc.boxes.size():
		doc.boxes[sel].x = to.x
		doc.boxes[sel].y = to.y
		_changed()


func rotate_selected(d: float) -> void:
	if sel >= 0 and sel < doc.boxes.size():
		doc.boxes[sel].yaw = wrapf(float(doc.boxes[sel].yaw) + d, -PI, PI)
		_changed()


func set_start(at: Vector2) -> void:
	var p: Array = _project_cl(at)
	start_xy = p[0]
	start_dirty = true
	dirty = true
	start_changed.emit({"x": start_xy.x, "y": start_xy.y, "yaw": float(p[1])})
	_check_due = App.elapsed_s() + 0.25
	_overlay.queue_redraw()


func box_at(p: Vector2) -> int:
	for i in range(doc.boxes.size() - 1, -1, -1):
		var b: Dictionary = doc.boxes[i]
		var d := (p - Vector2(float(b.x), float(b.y))).rotated(-float(b.yaw))
		if absf(d.x) <= float(b.w) * 0.5 + 0.06 and absf(d.y) <= float(b.d) * 0.5 + 0.06:
			return i
	return -1


## 중심선에서 가장 가까운 점과 그 방향(상자를 차로 방향으로 놓는다)
func _project_cl(p: Vector2) -> Array:
	var cl = view.get("centerline", PackedFloat32Array())
	if not (cl is PackedFloat32Array) or (cl as PackedFloat32Array).size() < 4:
		return [p, 0.0, 0.0]
	var a: PackedFloat32Array = cl
	var n := a.size() / 2
	var best := INF
	var bp := p
	var by := 0.0
	var s := 0.0
	var bs := 0.0
	for i in n:
		var p0 := Vector2(a[2 * i], a[2 * i + 1])
		var j := (i + 1) % n
		var p1 := Vector2(a[2 * j], a[2 * j + 1])
		var ab := p1 - p0
		var t := clampf((p - p0).dot(ab) / maxf(ab.length_squared(), 1e-9), 0.0, 1.0)
		var q := p0 + ab * t
		var dd := q.distance_squared_to(p)
		if dd < best:
			best = dd
			bp = q
			by = ab.angle()
			bs = s + ab.length() * t
		s += ab.length()
	return [bp, by, bs, s]


func _lane_yaw(p: Vector2) -> float:
	return float(_project_cl(p)[1])


## 출발선을 중심선을 따라 ds[m] 옮긴다
func shift_start(ds: float) -> void:
	var pr: Array = _project_cl(start_xy)
	var target := float(pr[2]) + ds
	var cl: PackedFloat32Array = view.get("centerline", PackedFloat32Array())
	var n := cl.size() / 2
	if n < 2:
		return
	var total := float(pr[3])
	target = fposmod(target, total)
	var s := 0.0
	for i in n:
		var p0 := Vector2(cl[2 * i], cl[2 * i + 1])
		var j := (i + 1) % n
		var p1 := Vector2(cl[2 * j], cl[2 * j + 1])
		var l := p0.distance_to(p1)
		if s + l >= target:
			set_start(p0.lerp(p1, (target - s) / maxf(l, 1e-6)))
			return
		s += l


# ------------------------------------------------------------------ 지도 입력(마우스)
func _to_sim(local: Vector2) -> Vector2:
	var cam: Camera3D = get_viewport().get_camera_3d()
	if cam == null:
		return Vector2.ZERO
	var vp := _map.get_global_transform_with_canvas() * local
	var o := cam.project_ray_origin(vp)
	var d := cam.project_ray_normal(vp)
	if absf(d.y) < 1e-6:
		return Vector2.ZERO
	var t := -o.y / d.y
	var g := o + d * t
	return Vector2(g.x, -g.z)


func _to_screen(p: Vector2) -> Vector2:
	var cam: Camera3D = get_viewport().get_camera_3d()
	if cam == null:
		return Vector2.ZERO
	var vp := cam.unproject_position(Geo.to_godot(p.x, p.y, 0.0))
	return _overlay.get_global_transform_with_canvas().affine_inverse() * vp


func _map_input(ev: InputEvent) -> void:
	if ev is InputEventMouseButton:
		var mb := ev as InputEventMouseButton
		var p := _to_sim(mb.position)
		if mb.button_index == MOUSE_BUTTON_LEFT and mb.pressed:
			if tool == "start":
				set_start(p)
				_drag_start = true
			else:
				var i: int = box_at(p)
				if i >= 0:
					sel = i
					_drag = i
					_drag_off = Vector2(float(doc.boxes[i].x), float(doc.boxes[i].y)) - p
					_refresh()
				else:
					add_box(p)
					_drag = sel
					_drag_off = Vector2.ZERO
		elif mb.button_index == MOUSE_BUTTON_LEFT and not mb.pressed:
			_drag = -1
			_drag_start = false
		elif mb.button_index == MOUSE_BUTTON_RIGHT:
			if mb.pressed:
				var i: int = box_at(p)
				if i >= 0:
					sel = i
					_refresh()
				_rot_drag = sel >= 0
			else:
				_rot_drag = false
		elif mb.pressed and mb.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN] and sel >= 0:
			rotate_selected(STEP_ROT * (1.0 if mb.button_index == MOUSE_BUTTON_WHEEL_UP else -1.0))
		_map.accept_event()
	elif ev is InputEventMouseMotion:
		var mm := ev as InputEventMouseMotion
		if _drag >= 0 and _drag < doc.boxes.size():
			move_selected(_to_sim(mm.position) + _drag_off)
		elif _drag_start:
			set_start(_to_sim(mm.position))
		elif _rot_drag:
			rotate_selected(-mm.relative.x * 0.01)


# ------------------------------------------------------------------ 지도 입력(키보드·게임패드)
func _enter_map() -> void:
	in_map = true
	grabbed = false
	if sel >= 0 and sel < doc.boxes.size():
		cursor = Vector2(float(doc.boxes[sel].x), float(doc.boxes[sel].y))
	elif tool == "start":
		cursor = start_xy
	var fo := get_viewport().gui_get_focus_owner()
	if fo:
		fo.release_focus()
	_overlay.queue_redraw()


func _leave_map() -> void:
	in_map = false
	grabbed = false
	if sel >= 0:
		(_rows.size as Control).grab_focus()
	else:
		focus_default()
	_overlay.queue_redraw()


func _unhandled_input(ev: InputEvent) -> void:
	if not visible:
		return
	if _naming:
		if ev.is_action_pressed("ui_cancel"):
			_finish_naming("")
			get_viewport().set_input_as_handled()
		return
	if ev is InputEventKey and (ev as InputEventKey).pressed and (ev as InputEventKey).keycode in [KEY_DELETE, KEY_BACKSPACE]:
		var fo := get_viewport().gui_get_focus_owner()
		if not (fo is LineEdit):
			delete_selected()
			get_viewport().set_input_as_handled()
			return
	if in_map:
		var dv := Vector2.ZERO
		if ev.is_action_pressed("ui_left", true): dv.x -= 1
		if ev.is_action_pressed("ui_right", true): dv.x += 1
		if ev.is_action_pressed("ui_up", true): dv.y += 1
		if ev.is_action_pressed("ui_down", true): dv.y -= 1
		if dv != Vector2.ZERO:
			var step := STEP_MOVE * (0.4 if Input.is_key_pressed(KEY_SHIFT) else 1.0)
			dv = _screen_dir(dv) * step
			if tool == "start":
				shift_start((dv.x + dv.y) / step * 0.25)
			else:
				cursor += dv
				if grabbed:
					move_selected(cursor)
			_overlay.queue_redraw()
			get_viewport().set_input_as_handled()
			return
		if ev.is_action_pressed("edit_rot_left"):
			rotate_selected(STEP_ROT)
			get_viewport().set_input_as_handled()
		elif ev.is_action_pressed("edit_rot_right"):
			rotate_selected(-STEP_ROT)
			get_viewport().set_input_as_handled()
		elif ev.is_action_pressed("edit_delete"):
			delete_selected()
			get_viewport().set_input_as_handled()
		elif ev.is_action_pressed("ui_accept"):
			if tool == "start":
				_leave_map()
			elif grabbed:
				grabbed = false
			else:
				var i: int = box_at(cursor)
				if i >= 0:
					sel = i
					grabbed = true
					_refresh()
				else:
					add_box(cursor)
					grabbed = true
			_overlay.queue_redraw()
			get_viewport().set_input_as_handled()
		elif ev.is_action_pressed("ui_cancel"):
			_leave_map()
			get_viewport().set_input_as_handled()
		return
	if ev.is_action_pressed("ui_cancel"):
		if sel >= 0:
			sel = -1
			_refresh()
			focus_default()
		else:
			_back()
		get_viewport().set_input_as_handled()
	elif ev.is_action_pressed("edit_delete") and sel >= 0:
		delete_selected()
		focus_default()
		get_viewport().set_input_as_handled()


## 화면의 위·오른쪽을 시뮬 방향으로(위에서 보는 카메라가 90° 돌아 있을 수 있다)
func _screen_dir(d: Vector2) -> Vector2:
	var c := _to_sim(Vector2(600, 500))
	var r := _to_sim(Vector2(700, 500)) - c
	var u := _to_sim(Vector2(600, 400)) - c
	return (r.normalized() * d.x + u.normalized() * d.y)


func _process(_dt: float) -> void:
	if not visible:
		return
	if _check_due > 0.0 and App.elapsed_s() >= _check_due:
		_check_due = -1.0
		_request_check()
	if _delete_armed > 0.0 and App.elapsed_s() > _delete_armed:
		_delete_armed = 0.0
		_del_btn.text = "삭제"
	if in_map:
		var ax := Vector2(Input.get_joy_axis(0, JOY_AXIS_LEFT_X), -Input.get_joy_axis(0, JOY_AXIS_LEFT_Y))
		if ax.length() > 0.2:
			var dv := _screen_dir(ax) * 1.2 * _dt
			if tool == "start":
				shift_start((ax.x + ax.y) * 2.0 * _dt)
			else:
				cursor += dv
				if grabbed:
					move_selected(cursor)
			_overlay.queue_redraw()


# ------------------------------------------------------------------ 그리기(고른 상자·막힌 상자·십자·출발선 손잡이)
func _problem_set() -> Dictionary:
	var out := {}
	for p in check.get("problems", []):
		out[int(p.i)] = true
	return out


func _draw_overlay() -> void:
	if course.is_empty() or not visible:
		return
	if App.args.has("debug-overlay"):
		print("TENTH_OVERLAY n=%d sel=%d p0=%s" % [doc.boxes.size(), sel, str(_to_screen(Vector2(float(doc.boxes[0].x), float(doc.boxes[0].y)))) if doc.boxes.size() > 0 else "-"])
	var bad: Dictionary = _problem_set()
	for i in doc.boxes.size():
		var b: Dictionary = doc.boxes[i]
		var c := Vector2(float(b.x), float(b.y))
		var hw := float(b.w) * 0.5
		var hd := float(b.d) * 0.5
		var pts := PackedVector2Array()
		for k in [Vector2(-hw, -hd), Vector2(hw, -hd), Vector2(hw, hd), Vector2(-hw, hd), Vector2(-hw, -hd)]:
			pts.append(_to_screen(c + (k as Vector2).rotated(float(b.yaw))))
		if i == sel:
			# 고른 상자: 6 px 바깥에 흰 테
			var sc0 := _to_screen(c)
			var out := PackedVector2Array()
			for q in pts:
				out.append(q + (q - sc0).normalized() * 8.0)
			_overlay.draw_polyline(out, Look.WHITE, 3.0, true)
		if bad.has(i):
			var sc := _to_screen(c)
			var r := (pts[0] - pts[2]).length() * 0.5 + 12.0
			_overlay.draw_arc(sc, r, 0.0, TAU, 40, Look.WHITE, 3.0, true)
	# 출발선 손잡이: 도구가 출발선이면 채운 점 + 고리
	if tool == "start":
		var sp := _to_screen(start_xy)
		_overlay.draw_circle(sp, 9.0, Look.WHITE)
		_overlay.draw_arc(sp, 18.0, 0.0, TAU, 32, Look.WHITE, 3.0, true)
	if in_map and tool == "box":
		var p := _to_screen(cursor)
		_overlay.draw_line(p + Vector2(-16, 0), p + Vector2(16, 0), Look.WHITE, 2.0)
		_overlay.draw_line(p + Vector2(0, -16), p + Vector2(0, 16), Look.WHITE, 2.0)


# ------------------------------------------------------------------ 저장·복제·삭제·시험 주행
func _on_save() -> void:
	if String(doc.id) == "" or String(doc.name) == "":
		_start_naming()
		return
	_save()


func _save() -> void:
	var m := {"course": String(course.id), "layout": {"id": String(doc.id), "name": String(doc.name), "boxes": doc.boxes}}
	if start_dirty:
		m["start"] = {"x": start_xy.x, "y": start_xy.y}
	SimLink.request("layout_save", m)


func _start_naming() -> void:
	_naming = true
	_title.visible = false
	_name_edit.visible = true
	var n: int = layouts.get("items", []).size() + 1
	var names: Array = layouts.get("items", []).map(func(it): return String(it.name))
	while names.has("배치 %d" % n):
		n += 1
	_name_edit.text = String(doc.name) if String(doc.name) != "" else "배치 %d" % n
	_name_edit.grab_focus()
	_name_edit.select_all()


func _finish_naming(text: String) -> void:
	_naming = false
	_name_edit.visible = false
	_title.visible = true
	if text.strip_edges() == "":
		focus_default()
		return
	doc.name = text.strip_edges()
	_save()
	Kit.word_button(_words, "저장").grab_focus()


## 시험 자동 흐름용: 이름을 바로 넣고 저장
func save_as(name: String) -> void:
	doc.name = name
	_save()


func _on_copy() -> void:
	if String(doc.id) != "":
		SimLink.request("layout_copy", {"course": String(course.id), "id": String(doc.id)})


func _on_delete() -> void:
	if String(doc.id) == "":
		return
	if _delete_armed <= 0.0:
		_del_btn.text = "한 번 더"
		_delete_armed = App.elapsed_s() + 3.0
		return
	_del_btn.text = "삭제"
	_delete_armed = 0.0
	SimLink.request("layout_delete", {"course": String(course.id), "id": String(doc.id)})
	doc = {"id": "", "name": "", "boxes": []}
	sel = -1
	_refresh()
	boxes_changed.emit(doc.boxes)


func _on_go() -> void:
	# 바꾼 것이 있으면 먼저 저장(이름이 없으면 "배치 N"), 저장 답이 오면 주행
	if String(doc.name) == "":
		var n: int = layouts.get("items", []).size() + 1
		var names: Array = layouts.get("items", []).map(func(it): return String(it.name))
		while names.has("배치 %d" % n):
			n += 1
		doc.name = "배치 %d" % n
	if dirty or String(doc.id) == "":
		_pending_go = true
		_save()
	else:
		test_drive.emit(String(course.id), String(doc.id))


var _pending_go := false


func _notification(what: int) -> void:
	if what == NOTIFICATION_VISIBILITY_CHANGED and not visible:
		_pending_go = false


func on_saved_for_go() -> void:
	if _pending_go:
		_pending_go = false
		test_drive.emit(String(course.id), String(doc.id))


func _back() -> void:
	in_map = false
	back_pressed.emit()


func primary_button() -> Button:
	return _go
