## 코스 편집(round3 14): 위에서 본 코스 위에 상자를 놓고·끌어 옮기고·돌리고·크기를 바꾸고·지운다. 출발선도 옮긴다.
## 왼쪽 기둥: 코스 이름 / 배치(저장된 배치 고르기) / 도구(호스·상자·출발선) — 상자를 고르면 도구 대신 그 상자의 줄
## (크기·가로·세로·높이·방향·놓임·치움) / 재는 값 / 시험 주행 / 저장·복제·삭제·뒤로.
## 오른쪽 위: 상자 수, 가장 좁은 틈, 상태(통과 | 막힘). 막힌 상자는 장면에서 흰 고리.
## 조작
##   마우스: 빈 곳 누름 = 상자 놓기(도구 상자) 또는 출발선 옮기기(도구 출발선) / 상자 누름 = 고르기 / 끌기 = 옮기기 /
##           오른쪽 끌기·Shift+휠 = 돌리기 / 휠 = 고른 줄 값 / Delete = 지우기 / Esc = 고름 풀기
##   키보드·게임패드: 도구에서 확인 = 지도로 들어감(십자 표시). 방향키·왼쪽 스틱 = 움직임, 확인(Ⓐ) = 놓기·고르기,
##           Q/E·LB/RB = 돌리기, Delete·Ⓧ = 지우기, 뒤로(Esc·Ⓑ) = 기둥으로. 출발선 도구에서는 방향키가 출발선을 코스를 따라 옮긴다.
## 호스(M4): 코스의 벽을 호스 한 가닥씩의 선으로 고친다(`HoseDoc`). 대회 코스는 서버가 지도에서 호스 선을 뽑아 주고, 저장하면
##   늘 새 코스가 된다(원본 보존). 마우스: 호스 누름 = 고르기, 고른 호스의 곡선 누름 = 점 넣기, 점 끌기 = 옮기기, 호스 끌기 = 통째
##   옮기기, 오른쪽 끌기·Shift+휠 = 돌리기, 빈 곳 누름 = 새 호스(누를 때마다 점, 첫 점 누름 = 고리로 닫기, Enter·오른쪽 누름 = 끝),
##   고른 끝점 + 빈 곳 = 그 끝에서 잇기, Delete = 점(점이 없으면 호스) 지우기, Ctrl+Z·Ctrl+Y = 되돌리기·다시 하기.
##   그리는 동안 서버가 닫힘·길이·최소 폭·좁은 곳을 다시 재고(0.2 s 뒤), 손을 멈추면 차가 돌 수 있는 최소 반지름까지(1.2 s 뒤).
## (12-01 사용성) 왼쪽 값 줄(배치·상자 값·굵기)은 눌러 고른 뒤에만 휠로 바뀐다(ValueRow). 마우스를 올리기만 하면 아무것도
##   바뀌지 않는다. 저장 안 한 것이 있으면 "뒤로"는 한 번 더 눌러야 나간다(Esc도 같음).
## 기다림(WaitMark): 배치 목록·배치·호스 선을 읽는 동안 제목 옆에 '읽는 중', 저장하는 동안 '저장' 낱말 자리에 '저장 중'.
##   0.3 s 안에 오면 아무것도 보이지 않는다. 실패 = 그 자리에 까닭 + 다시.
extends Control

signal back_pressed
signal test_drive(course_id: String, layout_id: String)
signal boxes_changed(boxes: Array)
signal start_changed(start: Dictionary)
signal test_drive_ftg(course_id: String)
signal course_switched(course_id: String)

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
var edit_wait: WaitMark                  # 배치 목록·배치·호스 선 읽기(제목 옆)
var save_wait: WaitMark                  # 배치 저장('저장' 낱말 자리)
var hsave_wait: WaitMark                 # 호스 코스 저장(호스 도구의 '저장' 낱말 자리)
var _edit_pending := {}                  # 답을 기다리는 읽기: layouts | layout | hoses
var _last_hname := ""

# 호스 도구(M4)
var hd: HoseDoc = null
var hsel := -1
var psel := -1
var drawing := -1
var hdirty := false
var hcheck: Dictionary = {}
var _hcheck_seq := 0
var _hcheck_due := -1.0
var _hfull_due := -1.0
var _hdrag := ""
var _hdrag_last := Vector2.ZERO
var _hdrag_moved := false
var _hpending_go := false
var _hsave_name := ""
var _hose_box: VBoxContainer
var _hrows := {}
var _hwords: MarginContainer
var _hstatus := {}
var _hloading := false
var draft := false
var made_how := "drawn"
var _kbd_cursor := false              # 십자는 키보드·게임패드로 움직였을 때만(마우스로 도구를 고른 뒤 화면 가운데 십자가 남지 않게)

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
	_layout_row = Kit.value_row("layout", Copy.EDIT_LAYOUT)
	_layout_row.stepped.connect(func(_k, d): _cycle_layout(d))
	col.add_child(_layout_row)
	_tool_box = VBoxContainer.new()
	_tool_box.add_theme_constant_override("separation", 0)
	col.add_child(_tool_box)
	for t in [["hose", Copy.EDIT_HOSE], ["box", Copy.EDIT_BOX], ["start", Copy.EDIT_START]]:
		var b := Kit.word(t[1], 92)
		b.add_theme_font_size_override("font_size", 52)
		b.set_meta("tool", t[0])
		b.pressed.connect(func(): _pick_tool(String(t[0]), true))
		_tool_box.add_child(b)
		_tools.append(b)
	# 방향 뒤집기(11-29 PM: 일부 코스는 주행 방향 근거가 없음): 출발선 옆. 누르면 바로 코스 파일에 반영(서버가 지도 이름에 ~rev)
	_rev_btn = Kit.word(Copy.EDIT_REVERSE, 92)
	_rev_btn.add_theme_font_size_override("font_size", 52)
	_rev_btn.pressed.connect(func():
		if draft or (hd != null and hdirty):
			if hd != null:
				hd.snapshot()
				hd.direction = "cw" if hd.direction == "ccw" else "ccw"
				_hchanged()
		else:
			SimLink.request("course_reverse", {"course": String(course.get("id", ""))}))
	_tool_box.add_child(_rev_btn)
	_tools.append(_rev_btn)
	Kit.fit_words(_tools)
	_tools.erase(_rev_btn)
	_box_box = VBoxContainer.new()
	_box_box.add_theme_constant_override("separation", 4)
	_box_box.visible = false
	col.add_child(_box_box)
	for kv in [["size", Copy.EDIT_SIZE], ["w", Copy.EDIT_W], ["d", Copy.EDIT_D], ["h", Copy.EDIT_H],
		["yaw", Copy.EDIT_YAW], ["on", Copy.EDIT_ON], ["off", Copy.EDIT_OFF]]:
		var r := Kit.value_row(kv[0], kv[1])
		r.custom_minimum_size.y = 72
		r.stepped.connect(_on_box_step)
		r.typed.connect(_on_box_typed)
		_box_box.add_child(r)
		_rows[kv[0]] = r
	_hose_box = VBoxContainer.new()
	_hose_box.add_theme_constant_override("separation", 4)
	_hose_box.visible = false
	col.add_child(_hose_box)
	var dr := Kit.value_row("hose_d", Copy.EDIT_HOSE_D)
	dr.stepped.connect(func(_k, d): _hose_step_d(d))
	dr.typed.connect(func(_k, t): _hose_typed_d(t))
	_hose_box.add_child(dr)
	_hrows["d"] = dr
	var hlen := Kit.value_row("hose_len", Copy.EDIT_HOSE_LEN)
	hlen.focus_mode = Control.FOCUS_NONE
	_hose_box.add_child(hlen)
	_hrows["len"] = hlen
	_hose_box.add_child(Kit.gap(18))
	var hw := Kit.words([Copy.EDIT_CUT, Copy.EDIT_JOIN, Copy.EDIT_ERASE])
	_hose_box.add_child(hw)
	Kit.word_button(hw, Copy.EDIT_CUT).pressed.connect(func(): hose_split())
	Kit.word_button(hw, Copy.EDIT_JOIN).pressed.connect(func(): hose_join())
	Kit.word_button(hw, Copy.EDIT_ERASE).pressed.connect(func(): hose_delete())
	_hrows["words"] = hw
	col.add_child(Kit.gap(24))
	_measures = HBoxContainer.new()
	_measures.add_theme_constant_override("separation", 64)
	var pad := Control.new()
	pad.custom_minimum_size = Vector2(Kit.TEXT_X - Kit.COL_X - 64, 0)
	_measures.add_child(pad)
	var a := Kit.stat(Copy.EDIT_LENGTH, &"Measure", &"Label22")
	var b2 := Kit.stat(Copy.EDIT_MIN_WIDTH, &"Measure", &"Label22")
	_len_l = a[1]
	_wid_l = b2[1]
	_measures.add_child(a[0])
	_measures.add_child(b2[0])
	col.add_child(_measures)
	col.add_child(Kit.gap(44))
	_go = Kit.primary(Copy.EDIT_TEST)
	_go.pressed.connect(_on_go)
	col.add_child(_go)
	col.add_child(Kit.gap(42))
	_words = Kit.words([Copy.SAVE, Copy.DUPLICATE, Copy.DELETE, Copy.BACK])
	col.add_child(_words)
	Kit.word_button(_words, Copy.SAVE).pressed.connect(_on_save)
	Kit.word_button(_words, Copy.DUPLICATE).pressed.connect(_on_copy)
	_del_btn = Kit.word_button(_words, Copy.DELETE)
	_del_btn.pressed.connect(_on_delete)
	Kit.word_button(_words, Copy.BACK).pressed.connect(func(): _back_asked())
	_hwords = Kit.words([Copy.SAVE, Copy.EDIT_UNDO, Copy.EDIT_REDO, Copy.BACK])
	_hwords.visible = false
	col.add_child(_hwords)
	Kit.word_button(_hwords, Copy.SAVE).pressed.connect(func(): _on_save())
	Kit.word_button(_hwords, Copy.EDIT_UNDO).pressed.connect(func(): hose_undo())
	Kit.word_button(_hwords, Copy.EDIT_REDO).pressed.connect(func(): hose_redo())
	Kit.word_button(_hwords, Copy.BACK).pressed.connect(func(): _back_asked())
	_status = Kit.top_right(self, [[Copy.EDIT_BOX_COUNT, "n"], [Copy.EDIT_GAP, "gap"], [Copy.EDIT_STATE, "state"]])
	_hstatus = Kit.top_right(self, [[Copy.EDIT_LOOP, "loop"], [Copy.EDIT_NARROW, "narrow"], [Copy.EDIT_RADIUS, "radius"]])
	(_hstatus.loop.get_meta("box") as Control).get_parent().visible = false
	edit_wait = WaitMark.make("edit", Vector2.ZERO).beside(_title)
	edit_wait.retry_pressed.connect(_edit_again)
	add_child(edit_wait)
	save_wait = WaitMark.make("layout_save", Vector2.ZERO).attach(Kit.word_button(_words, Copy.SAVE))
	save_wait.retry_pressed.connect(func(): _save())
	add_child(save_wait)
	hsave_wait = WaitMark.make("course_save", Vector2.ZERO).attach(Kit.word_button(_hwords, Copy.SAVE))
	hsave_wait.retry_pressed.connect(func(): _save_hoses(_last_hname))
	add_child(hsave_wait)
	SimLink.data_received.connect(_on_data)


## 읽기를 기다림(제목 옆 '읽는 중'): 여럿이면 다 올 때까지
func _ewait(kind: String) -> void:
	_edit_pending[kind] = true
	edit_wait.begin(Copy.LOADING, ["layouts", "layout_get", "hoses_get", "layout_copy"])


func _eanswer(kind: String) -> void:
	if _edit_pending.erase(kind) and _edit_pending.is_empty():
		edit_wait.done()


## 읽기 '다시': 기다리던 것을 다시 묻는다
func _edit_again() -> void:
	var cid := String(course.get("id", ""))
	if cid == "":
		edit_wait.clear()
		return
	for k in _edit_pending.keys():
		match String(k):
			"layouts": SimLink.request("layouts", {"course": cid})
			"layout":
				if String(doc.get("id", "")) != "":
					SimLink.request("layout_get", {"course": cid, "id": String(doc.id)})
				else:
					_edit_pending.erase(k)
			"hoses": SimLink.request("hoses_get", {"course": cid})
	if _edit_pending.is_empty():
		edit_wait.clear()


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
	draft = false
	_hose_reset()
	_pick_tool("box", false)
	_edit_pending.clear()
	_ewait("layouts")
	SimLink.request("layouts", {"course": String(course.id)})
	if layout_id != "":
		_ewait("layout")
		SimLink.request("layout_get", {"course": String(course.id), "id": layout_id})
	_refresh()


## 새 코스(M4): 저장 전 코스(빈 바닥 또는 자동 생성). 호스 도구로 바로 시작. how = drawn | generated
func open_draft(doc: Dictionary, how: String = "drawn") -> void:
	_build()
	course = {"id": "", "name": Copy.EDIT_NEW_COURSE, "user": true}
	draft = true
	made_how = how
	_title.text = Copy.EDIT_NEW_COURSE
	doc_reset_boxes()
	_hose_reset()
	hd = HoseDoc.from_dict(doc)
	hdirty = true
	_world_blank()
	tool = "hose"
	_pick_tool("hose", false)
	_hchanged(false)
	_refresh()


func doc_reset_boxes() -> void:
	doc = {"id": "", "name": "", "boxes": []}
	check = {}
	sel = -1
	dirty = false
	start_dirty = false
	in_map = false


func _hose_reset() -> void:
	hd = null
	hsel = -1
	psel = -1
	drawing = -1
	hdirty = false
	hcheck = {}
	_hdrag = ""
	_hpending_go = false
	_hloading = false
	var w := _world()
	if w != null:
		w.edit_hoses(false)


func _world() -> Node3D:
	return world if is_instance_valid(world) else null


func _world_blank() -> void:
	var w := _world()
	if w != null and hd != null:
		w.build_blank(hd.floor_rect)
		w.set_camera("plan", true)


func bind_view(pv: Dictionary) -> void:
	if String(pv.get("course", "")) != String(course.get("id", "")):
		return
	view = pv if pv.has("centerline") else _merge_view(pv)
	var st: Dictionary = pv.get("start", {})
	if not start_dirty and not st.is_empty():
		start_xy = Vector2(float(st.x), float(st.y))
	var s: Dictionary = pv.get("stats", {})
	if hd == null:
		_len_l.text = "%.1f m" % float(s.get("length_m", 0.0)) if not s.is_empty() else "—"
		_wid_l.text = "%.2f m" % float(s.get("min_width_m", 0.0)) if not s.is_empty() else "—"
	elif _world() != null:
		_world().edit_hoses(true, hose_curves())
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
	if not visible:
		return
	if kind in ["hoses", "hose_check", "course_saved"]:
		_on_hose_data(kind, m)
		return
	if String(m.get("course", "")) != String(course.get("id", "")):
		return
	match kind:
		"layouts":
			_eanswer("layouts")
			layouts = m
			if doc.id != "" and not _ids().has(String(doc.id)):
				doc = {"id": "", "name": "", "boxes": []}
			_refresh()
		"layout":
			_eanswer("layout")
			if bool(m.get("saved", false)):
				save_wait.done()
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
	_layout_row.set_value(String(doc.name) if String(doc.name) != "" else Copy.EDIT_NEW_LAYOUT, true)
	var has_sel: bool = sel >= 0 and sel < doc.boxes.size() and tool != "hose"
	var hmode := tool == "hose"
	var has_hsel: bool = hmode and hd != null and hsel >= 0 and hsel < hd.hoses.size()
	_box_box.visible = has_sel
	_hose_box.visible = has_hsel
	_tool_box.visible = not has_sel and not has_hsel
	_measures.visible = not has_sel
	_layout_row.visible = not hmode and not draft
	_words.visible = not hmode
	_hwords.visible = hmode
	(_status.n.get_meta("box") as Control).get_parent().visible = not hmode
	(_hstatus.loop.get_meta("box") as Control).get_parent().visible = hmode
	for b in _tools:
		var t := String(b.get_meta("tool"))
		(b as Button).disabled = draft and t == "box"
	if hmode:
		_refresh_hose()
	if has_sel:
		var b: Dictionary = doc.boxes[sel]
		_rows.size.set_value(_size_text(b))
		_rows.w.set_value("%.2f m" % float(b.w))
		_rows.d.set_value("%.2f m" % float(b.d))
		_rows.h.set_value("%.2f m" % float(b.h))
		var deg: int = int(round(rad_to_deg(wrapf(float(b.yaw), 0.0, TAU))))
		_rows.yaw.set_value("%d°" % (deg % 360))
		_rows.on.set_value(Copy.SECONDS_N % int(b.get("on", 0.0)))
		var off = b.get("off", "rule")
		var off_text := ""
		if str(off) == "rule":
			off_text = Copy.SECONDS_N % int(rule_remove) if rule_remove > 0.0 else Copy.EDIT_NO_OFF
		elif str(off) == "never":
			off_text = Copy.EDIT_NO_OFF
		else:
			off_text = Copy.SECONDS_N % int(float(off))
		_rows.off.set_value(off_text)
	_del_btn.disabled = String(doc.id) == ""
	Kit.word_button(_words, Copy.DUPLICATE).disabled = String(doc.id) == ""
	_rev_btn.visible = true
	_refresh_status()
	_overlay.queue_redraw()


func _size_text(b: Dictionary) -> String:
	return "%.2f × %.2f m" % [float(b.w), float(b.d)]


func _refresh_status() -> void:
	_status.n.text = str(doc.boxes.size())
	var gap = check.get("min_gap_m")
	_status.gap.text = ("%.2f m" % float(gap)) if gap != null else "—"
	var st := String(check.get("status", ""))
	_status.state.text = Copy.EDIT_BLOCKED if st == "blocked" else (Copy.EDIT_PASSABLE if doc.boxes.size() > 0 and st == "ok" else "—")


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
		_ewait("layout")
		SimLink.request("layout_get", {"course": String(course.id), "id": String(ids[i])})


func _pick_tool(t: String, enter_map: bool) -> void:
	if t == "box" and draft:
		return
	var was := tool
	tool = t
	if t == "hose":
		sel = -1
		if hd == null and not _hloading and String(course.get("id", "")) != "":
			_hloading = true
			_ewait("hoses")
			SimLink.request("hoses_get", {"course": String(course.id)})
		elif hd != null and _world() != null:
			_world().edit_hoses(true, hose_curves())
	elif hd != null and not hdirty and _world() != null:
		_world().edit_hoses(false)                 # 고친 것이 없으면 서버 기하로 돌아감
	if was != t:
		_refresh()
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
	if hd != null and (draft or hdirty):
		hd.start = start_xy                  # 새 코스·고친 호스: 저장할 코스에 출발선이 같이 간다
		hdirty = true
		_hcheck_due = App.elapsed_s() + 0.2
		start_changed.emit({"x": start_xy.x, "y": start_xy.y, "yaw": float(p[1])})
		_overlay.queue_redraw()
		return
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
	if hd != null and (draft or hdirty) and hcheck.get("centerline") is PackedFloat32Array:
		cl = hcheck.centerline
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
	if hd != null and (draft or hdirty) and hcheck.get("centerline") is PackedFloat32Array:
		cl = hcheck.centerline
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
	if get_viewport() == null:
		return Vector2.ZERO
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
	if get_viewport() == null:
		return Vector2.ZERO
	var cam: Camera3D = get_viewport().get_camera_3d()
	if cam == null:
		return Vector2.ZERO
	var vp := cam.unproject_position(Geo.to_godot(p.x, p.y, 0.0))
	return _overlay.get_global_transform_with_canvas().affine_inverse() * vp


func _map_input(ev: InputEvent) -> void:
	if tool == "hose":
		_hose_map_input(ev)
		return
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
	_kbd_cursor = false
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
	if tool == "hose" and hd != null and _hose_key(ev):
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
			_kbd_cursor = true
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
			_back_asked()
		get_viewport().set_input_as_handled()
	elif ev.is_action_pressed("edit_delete") and sel >= 0:
		delete_selected()
		focus_default()
		get_viewport().set_input_as_handled()


## 호스 도구의 키: 되돌리기·다시 하기, 지우기, 그리기 끝, 고름 풀기, (지도 안) 십자 움직임·누름·옮기기·돌리기
func _hose_key(ev: InputEvent) -> bool:
	if ev is InputEventKey and (ev as InputEventKey).pressed:
		var k := ev as InputEventKey
		var fo := get_viewport().gui_get_focus_owner()
		if fo is LineEdit:
			return false
		if k.ctrl_pressed and k.keycode == KEY_Z:
			if k.shift_pressed:
				hose_redo()
			else:
				hose_undo()
			return true
		if k.ctrl_pressed and k.keycode == KEY_Y:
			hose_redo()
			return true
		if k.keycode in [KEY_DELETE, KEY_BACKSPACE] and not (fo is ValueRow and (fo as ValueRow)._typing != ""):
			hose_delete_point()
			return true
		if k.keycode in [KEY_ENTER, KEY_KP_ENTER] and drawing >= 0:
			hose_finish_drawing()
			return true
	if in_map:
		var dv := Vector2.ZERO
		if ev.is_action_pressed("ui_left", true): dv.x -= 1
		if ev.is_action_pressed("ui_right", true): dv.x += 1
		if ev.is_action_pressed("ui_up", true): dv.y += 1
		if ev.is_action_pressed("ui_down", true): dv.y -= 1
		if dv != Vector2.ZERO:
			_kbd_cursor = true
			var step := STEP_MOVE * (0.4 if Input.is_key_pressed(KEY_SHIFT) else 1.0)
			dv = _screen_dir(dv) * step
			cursor += dv
			if grabbed and hsel >= 0:
				if psel >= 0:
					hd.move_point(hsel, psel, cursor)
				else:
					hd.move_hose(hsel, dv)
				_hchanged()
			_overlay.queue_redraw()
			return true
		if ev.is_action_pressed("edit_rot_left") and hsel >= 0:
			hd.snapshot()
			hd.rotate_hose(hsel, STEP_ROT * 0.2)
			_hchanged()
			return true
		if ev.is_action_pressed("edit_rot_right") and hsel >= 0:
			hd.snapshot()
			hd.rotate_hose(hsel, -STEP_ROT * 0.2)
			_hchanged()
			return true
		if ev.is_action_pressed("edit_delete"):
			hose_delete_point()
			return true
		if ev.is_action_pressed("ui_accept"):
			if grabbed:
				grabbed = false
			else:
				var kind := hose_press(cursor)
				if kind != "":
					hd.snapshot()
					grabbed = true
			_overlay.queue_redraw()
			return true
		if ev.is_action_pressed("ui_cancel"):
			if drawing >= 0:
				hose_finish_drawing()
			else:
				_leave_map()
			return true
		return false
	if ev.is_action_pressed("ui_cancel"):
		if drawing >= 0:
			hose_finish_drawing()
			return true
		if hsel >= 0:
			hose_select(-1, -1)
			focus_default()
			return true
	return false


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
	if _hcheck_due > 0.0 and App.elapsed_s() >= _hcheck_due:
		_hcheck_due = -1.0
		_request_hcheck(false)
	if _hfull_due > 0.0 and App.elapsed_s() >= _hfull_due and _hdrag == "":
		_hfull_due = -1.0
		_request_hcheck(true)
	if _delete_armed > 0.0 and App.elapsed_s() > _delete_armed:
		_delete_armed = 0.0
		_del_btn.text = Copy.DELETE
	if _back_armed > 0.0 and App.elapsed_s() > _back_armed:
		_back_armed = 0.0
		for w in [_words, _hwords]:
			Kit.word_button(w, Copy.BACK).text = Copy.BACK
	if in_map:
		var ax := Vector2(Input.get_joy_axis(0, JOY_AXIS_LEFT_X), -Input.get_joy_axis(0, JOY_AXIS_LEFT_Y))
		if ax.length() > 0.2:
			_kbd_cursor = true
			var dv := _screen_dir(ax) * 1.2 * _dt
			if tool == "start":
				shift_start((ax.x + ax.y) * 2.0 * _dt)
			elif tool == "hose":
				cursor += dv
				if grabbed and hd != null and hsel >= 0:
					if psel >= 0:
						hd.move_point(hsel, psel, cursor)
					else:
						hd.move_hose(hsel, dv)
					_hchanged()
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
	if hd != null and (tool == "hose" or hdirty):
		_draw_hoses_overlay()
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
	if in_map and tool == "box" and _kbd_cursor:
		var p := _to_screen(cursor)
		_overlay.draw_line(p + Vector2(-16, 0), p + Vector2(16, 0), Look.WHITE, 2.0)
		_overlay.draw_line(p + Vector2(0, -16), p + Vector2(0, 16), Look.WHITE, 2.0)



# ------------------------------------------------------------------ 호스(M4)
func _on_hose_data(kind: String, m: Dictionary) -> void:
	match kind:
		"hoses":
			if String(m.get("course", "")) != String(course.get("id", "")):
				return
			_eanswer("hoses")
			_hloading = false
			hd = HoseDoc.from_dict(m.get("doc", {}))
			hsel = -1
			psel = -1
			drawing = -1
			hdirty = false
			_apply_hcheck(m.get("check", {}))
			if tool == "hose" and _world() != null:
				_world().edit_hoses(true, hose_curves())
			_refresh()
			_hfull_due = App.elapsed_s() + 0.3
		"hose_check":
			if int(m.get("seq", -1)) != _hcheck_seq or hd == null:
				return
			_apply_hcheck(m.get("check", {}))
		"course_saved":
			if String(m.get("was", "")) != String(course.get("id", "")) and not draft:
				return
			hsave_wait.done()
			var nid := String(m.get("id", ""))
			for it in SimLink.catalog.get("courses", []):
				if String(it.id) == nid:
					course = it
			draft = false
			hdirty = false
			_title.text = String(course.get("name", ""))
			_apply_hcheck(m.get("check", {}))
			print("TENTH_COURSE_SAVED %s %s" % [nid, String(course.get("name", ""))])
			course_switched.emit(nid)
			SimLink.request("layouts", {"course": nid})
			_refresh()
			if _hpending_go:
				_hpending_go = false
				test_drive_ftg.emit(nid)


func _apply_hcheck(c: Dictionary) -> void:
	if c.is_empty():
		return
	var keep_radius: Variant = hcheck.get("radius_m") if not c.has("radius_m") and not hdirty else null
	hcheck = c
	if keep_radius != null:
		hcheck["radius_m"] = keep_radius
	var w := _world()
	if w != null and c.has("lane"):
		var b: Array = c.get("bounds", [])
		var r := Rect2(float(b[0]), float(b[1]), float(b[2]) - float(b[0]), float(b[3]) - float(b[1])) if b.size() == 4 and draft else Rect2()
		w.edit_lane(c.lane, r)
	_refresh_hose()
	_overlay.queue_redraw()


func hose_curves() -> Array:
	var out := []
	if hd == null:
		return out
	for i in hd.hoses.size():
		out.append([hd.curve(i), float(hd.hoses[i].d), bool(hd.hoses[i].closed)])
	return out


func _refresh_hose() -> void:
	if hd == null:
		_len_l.text = "—"
		_wid_l.text = "—"
		_hstatus.loop.text = "—"
		_hstatus.narrow.text = "—"
		_hstatus.radius.text = "—"
		return
	var L = hcheck.get("length_m")
	var W = hcheck.get("min_width_m")
	_len_l.text = ("%.1f m" % float(L)) if L != null else "—"
	_wid_l.text = ("%.2f m" % float(W)) if W != null else "—"
	_hstatus.loop.text = Copy.EDIT_CLOSED if bool(hcheck.get("closed", false)) else Copy.EDIT_OPEN
	_hstatus.narrow.text = str(hcheck.get("narrow", []).size()) if bool(hcheck.get("closed", false)) else "—"
	var R = hcheck.get("radius_m")
	_hstatus.radius.text = ("%.2f m" % float(R)) if R != null else "—"
	if hsel >= 0 and hsel < hd.hoses.size():
		_hrows.d.set_value("%.2f m" % float(hd.hoses[hsel].d))
		_hrows.len.set_value("%.1f m" % hd.curve_length(hsel), false)
		Kit.word_button(_hrows.words, Copy.EDIT_CUT).disabled = psel < 0
		Kit.word_button(_hrows.words, Copy.EDIT_JOIN).disabled = not hd.is_end(hsel, psel)
	Kit.word_button(_hwords, Copy.EDIT_UNDO).disabled = not hd.can_undo()
	Kit.word_button(_hwords, Copy.EDIT_REDO).disabled = not hd.can_redo()


## 호스를 바꾼 뒤: 장면을 바로 다시 그리고, 0.2 s 뒤 빠른 검사, 1.2 s 뒤 최소 반지름까지
func _hchanged(mark_dirty: bool = true) -> void:
	if mark_dirty:
		hdirty = true
	if hcheck.has("radius_m"):
		hcheck.erase("radius_m")
	var w := _world()
	if w != null:
		w.edit_hoses(true, hose_curves())
	_hcheck_due = App.elapsed_s() + 0.2
	_hfull_due = App.elapsed_s() + 1.2
	_refresh()
	_overlay.queue_redraw()


func _request_hcheck(full: bool) -> void:
	if hd == null:
		return
	_hcheck_seq += 1
	SimLink.request("hoses_check", {"course": String(course.get("id", "")) if not draft else "_new", "doc": hd.to_dict(),
		"seq": _hcheck_seq, "full": full})


func _px_m(px: float) -> float:
	var a := _to_sim(Vector2(600, 500))
	var b := _to_sim(Vector2(600 + px, 500))
	return maxf(a.distance_to(b), 0.01)


func _hose_step_d(d: int) -> void:
	if hd == null or hsel < 0:
		return
	hd.snapshot()
	hd.hoses[hsel].d = clampf(snappedf(float(hd.hoses[hsel].d) + 0.01 * d, 0.01), 0.05, 0.30)
	hd.touched(hsel)
	_hchanged()


func _hose_typed_d(t: String) -> void:
	if hd == null or hsel < 0 or not t.strip_edges().is_valid_float():
		return
	var v := float(t.strip_edges())
	if v > 1.0:
		v /= 100.0                      # cm로 쳤으면 m로
	hd.snapshot()
	hd.hoses[hsel].d = clampf(snappedf(v, 0.005), 0.05, 0.30)
	hd.touched(hsel)
	_hchanged()


func hose_select(hi: int, k: int = -1) -> void:
	hsel = hi
	psel = k
	_refresh()
	_overlay.queue_redraw()


func hose_split() -> void:
	if hd == null or hsel < 0 or psel < 0:
		return
	hd.snapshot()
	var r: Array = hd.split(hsel, psel)
	hsel = int(r[0])
	psel = int(r[1])
	_hchanged()


func hose_join() -> void:
	if hd == null or hsel < 0 or psel < 0:
		return
	hd.snapshot()
	var n0 := hd.hoses.size()
	var me: Vector2 = (hd.hoses[hsel].pts as PackedVector2Array)[psel]
	if hd.join(hsel, psel):
		# 잇고 나면 번호가 바뀔 수 있다: 이은 자리에서 다시 찾는다
		var f: Array = hd.point_at(me, 0.2)
		hsel = int(f[0]) if int(f[0]) >= 0 else mini(hsel, hd.hoses.size() - 1)
		psel = -1
		_hchanged()
	else:
		hd.undo()
		hd._redo.clear()


func hose_delete() -> void:
	if hd == null or hsel < 0:
		return
	hd.snapshot()
	hd.delete_hose(hsel)
	hsel = -1
	psel = -1
	drawing = -1
	_hchanged()


func hose_delete_point() -> void:
	if hd == null or hsel < 0:
		return
	if psel < 0:
		hose_delete()
		return
	hd.snapshot()
	var gone := hd.delete_point(hsel, psel)
	if gone:
		hsel = -1
		psel = -1
		drawing = -1
	else:
		psel = mini(psel, (hd.hoses[hsel].pts as PackedVector2Array).size() - 1)
	_hchanged()


func hose_undo() -> void:
	if hd != null and hd.undo():
		hsel = mini(hsel, hd.hoses.size() - 1)
		psel = -1
		drawing = -1
		_hchanged()


func hose_redo() -> void:
	if hd != null and hd.redo():
		hsel = mini(hsel, hd.hoses.size() - 1)
		psel = -1
		drawing = -1
		_hchanged()


## 새 호스 그리기를 끝낸다(점이 하나뿐이면 지움)
func hose_finish_drawing() -> void:
	if hd == null or drawing < 0:
		return
	if drawing < hd.hoses.size() and (hd.hoses[drawing].pts as PackedVector2Array).size() < 2:
		hd.delete_hose(drawing)
		hsel = -1
	drawing = -1
	psel = -1
	_hchanged()


## 지도 위 한 번 누름(마우스·확인 단추 공용). 돌려주는 것: 끌기 종류("point" | "hose" | "")
func hose_press(p: Vector2) -> String:
	if hd == null:
		return ""
	var rp := maxf(_px_m(11.0), 0.05)
	if drawing >= 0 and drawing < hd.hoses.size():
		var pts: PackedVector2Array = hd.hoses[drawing].pts
		if pts.size() >= 3 and pts[0].distance_to(p) < rp:
			hd.snapshot()
			hd.hoses[drawing].closed = true
			hd.touched(drawing)
			hsel = drawing
			psel = -1
			drawing = -1
			_hchanged()
			return ""
		hd.snapshot()
		psel = hd.extend(drawing, pts.size() - 1, p)
		hsel = drawing
		_hchanged()
		return ""
	# 고르지 않은 호스를 누르면 먼저 그 호스를 고른다(끌면 통째로 옮김). 고른 호스에서만 점을 잡고 넣는다
	var h0: Array = hd.hose_at(p, maxf(_px_m(9.0), 0.04))
	if int(h0[0]) >= 0 and int(h0[0]) != hsel:
		var near: Array = hd.point_at(p, maxf(_px_m(9.0), 0.04), hsel)
		if not (hsel >= 0 and int(near[0]) == hsel):
			hose_select(int(h0[0]), -1)
			return "hose"
	var f: Array = hd.point_at(p, rp, hsel)
	if int(f[0]) >= 0 and (int(f[0]) == hsel or hsel < 0):
		hose_select(int(f[0]), int(f[1]))
		return "point"
	var h: Array = hd.hose_at(p, maxf(_px_m(10.0), 0.05))
	if int(h[0]) >= 0:
		if int(h[0]) == hsel:
			hd.snapshot()
			psel = hd.insert_point(hsel, hd.insert_index(hsel, h[2]), h[2])
			_hdrag_moved = true          # 넣은 점을 끄는 동안은 같은 되돌리기 한 번
			_hchanged()
			return "point"
		hose_select(int(h[0]), -1)
		return "hose"
	# 빈 곳
	if hsel >= 0 and hd.is_end(hsel, psel):
		hd.snapshot()
		psel = hd.extend(hsel, psel, p)
		_hchanged()
		return "point"
	if hsel >= 0:
		hose_select(-1, -1)
		return ""
	hd.snapshot()
	drawing = hd.new_hose(p)
	hsel = drawing
	psel = 0
	_hchanged()
	return ""


func _hose_map_input(ev: InputEvent) -> void:
	if ev is InputEventMouseButton:
		var mb := ev as InputEventMouseButton
		var p := _to_sim(mb.position)
		if mb.button_index == MOUSE_BUTTON_LEFT and mb.pressed:
			if mb.double_click and drawing >= 0:
				hose_finish_drawing()
			else:
				_hdrag_moved = false
				_hdrag = hose_press(p)
				_hdrag_last = p
		elif mb.button_index == MOUSE_BUTTON_LEFT and not mb.pressed:
			_hdrag = ""
		elif mb.button_index == MOUSE_BUTTON_RIGHT:
			if mb.pressed:
				if drawing >= 0:
					hose_finish_drawing()
				else:
					var h: Array = hd.hose_at(p, maxf(_px_m(10.0), 0.05)) if hd != null else [-1]
					if int(h[0]) >= 0:
						hose_select(int(h[0]), -1)
					_hdrag = "rot" if hsel >= 0 else ""
					_hdrag_moved = false
					_hdrag_last = p
			else:
				_hdrag = ""
		elif mb.pressed and mb.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN] and hsel >= 0 and mb.shift_pressed:
			hd.snapshot()
			hd.rotate_hose(hsel, STEP_ROT * 0.2 * (1.0 if mb.button_index == MOUSE_BUTTON_WHEEL_UP else -1.0))
			_hchanged()
		_map.accept_event()
	elif ev is InputEventMouseMotion and _hdrag != "" and hd != null and hsel >= 0:
		var mm := ev as InputEventMouseMotion
		var p := _to_sim(mm.position)
		if not _hdrag_moved:
			hd.snapshot()
			_hdrag_moved = true
		match _hdrag:
			"point":
				if psel >= 0:
					hd.move_point(hsel, psel, p)
			"hose":
				hd.move_hose(hsel, p - _hdrag_last)
			"rot":
				hd.rotate_hose(hsel, -mm.relative.x * 0.004)
		_hdrag_last = p
		_hchanged()


func _draw_hoses_overlay() -> void:
	if hd == null:
		return
	# 바닥 경계(새 코스): 흐린 선
	if draft:
		var r := hd.floor_rect
		var q := PackedVector2Array([_to_screen(r.position), _to_screen(Vector2(r.end.x, r.position.y)), _to_screen(r.end),
			_to_screen(Vector2(r.position.x, r.end.y)), _to_screen(r.position)])
		_overlay.draw_polyline(q, Look.FAINT, 2.0, true)
	for hi in hd.hoses.size():
		var pts: PackedVector2Array = hd.hoses[hi].pts
		var big := hi == hsel
		for k in pts.size():
			var sp := _to_screen(pts[k])
			if big and k == psel:
				continue
			# 조절점: 검은 점 + 흰 테(호스가 가늘어도 끊겨 보이지 않게). 고른 호스는 크게
			_overlay.draw_circle(sp, 6.5 if big else 3.2, Look.INK)
			_overlay.draw_arc(sp, 7.0 if big else 3.6, 0.0, TAU, 16, Color(Look.WHITE, 0.95 if big else 0.8), 1.5 if big else 1.2, true)
		if big and psel >= 0 and psel < pts.size():
			var sp := _to_screen(pts[psel])
			_overlay.draw_circle(sp, 9.0, Look.WHITE)
			_overlay.draw_arc(sp, 18.0, 0.0, TAU, 32, Look.WHITE, 3.0, true)
		if hi == drawing and pts.size() >= 3:
			_overlay.draw_arc(_to_screen(pts[0]), 14.0, 0.0, TAU, 28, Look.WHITE, 2.0, true)
	# 좁은 곳: 흰 고리
	if bool(hcheck.get("closed", false)):
		for n in hcheck.get("narrow", []):
			_overlay.draw_arc(_to_screen(Vector2(float(n.x), float(n.y))), 26.0, 0.0, TAU, 40, Look.WHITE, 3.0, true)
		for t in hcheck.get("tight", []):              # 호스가 0.3 m보다 세게 꺾인 채 남은 곳
			_overlay.draw_arc(_to_screen(Vector2(float(t.x), float(t.y))), 20.0, 0.0, TAU, 32, Look.WHITE, 3.0, true)
		if hcheck.has("radius_ok") and not bool(hcheck.get("radius_ok", true)) and hcheck.has("radius_at") and hcheck.has("radius_m"):
			var ra: Dictionary = hcheck.radius_at
			_overlay.draw_arc(_to_screen(Vector2(float(ra.x), float(ra.y))), 32.0, 0.0, TAU, 40, Look.WHITE, 3.0, true)
	if in_map and tool == "hose" and _kbd_cursor:
		var p := _to_screen(cursor)
		_overlay.draw_line(p + Vector2(-16, 0), p + Vector2(16, 0), Look.WHITE, 2.0)
		_overlay.draw_line(p + Vector2(0, -16), p + Vector2(0, 16), Look.WHITE, 2.0)


## 호스 저장: 사용자 코스는 그대로 덮어쓰고, 대회 코스·새 코스는 이름을 받아 새 코스로
func _save_hoses(name: String) -> void:
	if hd == null:
		return
	_last_hname = name
	hsave_wait.begin(Copy.SAVING, ["course_save"])
	SimLink.request("course_save", {"course": "" if draft else String(course.get("id", "")), "doc": hd.to_dict(),
		"name": name, "how": made_how if draft else ("edited" if not bool(course.get("user", false)) else "edited")})


func _suggest_name() -> String:
	var names: Array = SimLink.catalog.get("courses", []).map(func(c): return String(c.name))
	if draft:
		return ""
	var base := String(course.get("name", ""))
	var k := 2
	while names.has("%s (%d)" % [base, k]):
		k += 1
	return "%s (%d)" % [base, k]


## 자동 흐름용: near에 가장 가까운 호스 곡선에서 두 조절점 사이 한가운데 점(그 호스를 통째로 끌 자리)
func hose_grab_point(near: Vector2) -> Vector2:
	if hd == null:
		return near
	var h: Array = hd.hose_at(near, 3.0)
	if int(h[0]) < 0:
		return near
	var pts: PackedVector2Array = hd.hoses[int(h[0])].pts
	var k := hd.insert_index(int(h[0]), h[2])
	var a := pts[(k - 1 + pts.size()) % pts.size()]
	var b := pts[k % pts.size()]
	var c: Array = hd.hose_at((a + b) * 0.5, 1.0)
	return c[2] if int(c[0]) == int(h[0]) else h[2]


## 시험 자동 흐름용: 이름을 바로 넣고 호스 코스를 저장
func save_hoses_as(name: String) -> void:
	_save_hoses(name)


# ------------------------------------------------------------------ 저장·복제·삭제·시험 주행
func _on_save() -> void:
	if save_wait.is_waiting() or hsave_wait.is_waiting():
		return                                  # 저장하는 중
	if tool == "hose" or (hd != null and hdirty):
		if hd == null:
			return
		if draft or not bool(course.get("user", false)):
			_start_naming()
		else:
			_save_hoses(String(course.get("name", "")))
		return
	if String(doc.id) == "" or String(doc.name) == "":
		_start_naming()
		return
	_save()


func _save() -> void:
	var m := {"course": String(course.id), "layout": {"id": String(doc.id), "name": String(doc.name), "boxes": doc.boxes}}
	if start_dirty:
		m["start"] = {"x": start_xy.x, "y": start_xy.y}
	save_wait.begin(Copy.SAVING, ["layout_save"])
	SimLink.request("layout_save", m)


func _start_naming() -> void:
	_naming = true
	_title.visible = false
	_name_edit.visible = true
	if tool == "hose" or (hd != null and hdirty):
		_name_edit.text = _suggest_name()
		_name_edit.grab_focus()
		_name_edit.select_all()
		return
	var n: int = layouts.get("items", []).size() + 1
	var names: Array = layouts.get("items", []).map(func(it): return String(it.name))
	while names.has(Copy.EDIT_LAYOUT_N % n):
		n += 1
	_name_edit.text = String(doc.name) if String(doc.name) != "" else Copy.EDIT_LAYOUT_N % n
	_name_edit.grab_focus()
	_name_edit.select_all()


func _finish_naming(text: String) -> void:
	_naming = false
	_name_edit.visible = false
	_title.visible = true
	if text.strip_edges() == "":
		_hpending_go = false
		focus_default()
		return
	if tool == "hose" or (hd != null and hdirty):
		_save_hoses(text.strip_edges())
		Kit.word_button(_hwords, Copy.SAVE).grab_focus()
		return
	doc.name = text.strip_edges()
	_save()
	Kit.word_button(_words, Copy.SAVE).grab_focus()


## 시험 자동 흐름용: 이름을 바로 넣고 저장
func save_as(name: String) -> void:
	doc.name = name
	_save()


func _on_copy() -> void:
	if String(doc.id) != "":
		_ewait("layout")
		SimLink.request("layout_copy", {"course": String(course.id), "id": String(doc.id)})


func _on_delete() -> void:
	if String(doc.id) == "":
		return
	if _delete_armed <= 0.0:
		_del_btn.text = Copy.EDIT_DELETE_CONFIRM
		_delete_armed = App.elapsed_s() + 3.0
		return
	_del_btn.text = Copy.DELETE
	_delete_armed = 0.0
	SimLink.request("layout_delete", {"course": String(course.id), "id": String(doc.id)})
	doc = {"id": "", "name": "", "boxes": []}
	sel = -1
	_refresh()
	boxes_changed.emit(doc.boxes)


func _on_go() -> void:
	# 호스(M4): 고친 것이 있거나 대회 코스·새 코스면 먼저 저장(이름 받기), 저장 답이 오면 Follow-the-Gap으로 시험 주행
	if tool == "hose" or (hd != null and hdirty):
		if hd != null and (hdirty or draft or not bool(course.get("user", false))):
			_hpending_go = true
			_on_save()
		else:
			test_drive_ftg.emit(String(course.get("id", "")))
		return
	# 바꾼 것이 있으면 먼저 저장(이름이 없으면 "배치 N"), 저장 답이 오면 주행
	if String(doc.name) == "":
		var n: int = layouts.get("items", []).size() + 1
		var names: Array = layouts.get("items", []).map(func(it): return String(it.name))
		while names.has(Copy.EDIT_LAYOUT_N % n):
			n += 1
		doc.name = Copy.EDIT_LAYOUT_N % n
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


## 뒤로(낱말·Esc): 저장 안 한 상자 배치·출발선·호스가 있으면 한 번 더 눌러야 나간다(3 s 안, 낱말 글 = "저장 안 함 · 한 번 더")
var _back_armed := 0.0


func _back_asked() -> void:
	var unsaved := dirty or start_dirty or (hd != null and hdirty)
	if not unsaved or (_back_armed > 0.0 and App.elapsed_s() <= _back_armed):
		_back_armed = 0.0
		for w in [_words, _hwords]:
			Kit.word_button(w, Copy.BACK).text = Copy.BACK
		_back()
		return
	_back_armed = App.elapsed_s() + 3.0
	for w in [_words, _hwords]:
		Kit.word_button(w, Copy.BACK).text = Copy.EDIT_LEAVE


func _back() -> void:
	for w in [edit_wait, save_wait, hsave_wait]:
		(w as WaitMark).clear()
	_edit_pending.clear()
	_back_armed = 0.0
	in_map = false
	_hose_reset()
	draft = false
	back_pressed.emit()


func primary_button() -> Button:
	return _go
