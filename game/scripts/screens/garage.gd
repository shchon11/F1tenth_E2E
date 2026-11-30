## 차고(round3 10~12): 차가 주인공인 장면. 첫 화면 = 차(값 줄, 좌우로 다른 차) + 부품 갈래 낱말 목록 + 복제 · 삭제 · 뒤로.
## 갈래에 들어가면 그 부품의 값 줄들: 줄을 고르면(초점) 범위·출처가 펼쳐지고, 좌우·휠·숫자 입력으로 바꾼다. 바꾼 값이 있을 때만
## "저장" 주 버튼이 생긴다(기본 차는 덮어쓰지 않고 이름을 받아 새 차로). 손으로 고친 값의 출처는 "가정"(서버가 기록).
## 읽기 전용 줄(시뮬 코어를 고쳐야 들어가는 값)은 초점을 받아 범위·출처와 "시뮬 읽기 전용"을 펼치지만 값을 바꾸지 않는다.
## 센서 갈래: 장면 바닥에 LiDAR 시야가 그려지고 장착 위치·높이·기울기·방향·시야·거리를 바꾸면 따라 움직인다. 마지막 줄
## "달릴 수 있는 드라이버" = 바꾼 센서로 고를 수 있는 드라이버 수(서버의 호환 검사, 저장 전에도).
## 자료(값·형식·출처)는 서버가 보낸다(car 메시지). 이 화면은 화면 단위의 숫자만 바꾸고 SI로 되돌려 보낸다.
## (12-01 사용성) 값 줄은 눌러 고른 뒤에만 휠·끌기로 바뀐다(고르지 않은 줄 위의 휠 = 목록 굴리기, ListScroll). 저장하면 주 버튼
## 자리에 "저장함"이 잠깐 남는다. 저장 안 한 값이 있으면 "뒤로"(첫 화면)는 한 번 더 눌러야 나간다(바꾼 값을 잃지 않게).
## 기다림(WaitMark): 차 값(부품·갈래 줄)을 읽는 동안 제목 옆에 '읽는 중'(복제는 '만드는 중'), 저장하는 동안 누른 단추 자리에
## '저장 중'. 0.3 s 안에 오면 아무것도 보이지 않는다. 실패 = 그 자리에 까닭 + 다시.
extends Control

signal back_pressed
signal scene_changed(mode: String, data: Dictionary)
signal cars_changed

const BRANCHES := [["chassis", Copy.GARAGE_CHASSIS], ["tires", Copy.GARAGE_TIRES], ["drive", Copy.GARAGE_DRIVE],
	["steering", Copy.GARAGE_STEERING], ["sensors", Copy.GARAGE_SENSORS],
	["compute", Copy.GARAGE_COMPUTE], ["appearance", Copy.GARAGE_LOOKS]]       # 서버 cars.BRANCHES와 같은 차례

var cars: Array = []                 # cars 메시지의 items
var car: Dictionary = {}             # car 메시지의 car(view)
var compat: Dictionary = {}
## (M6-S 3단계) 3D LiDAR 차의 차고 그림용 점(서버가 그 기종의 빔 표로 둥근 방을 추적: {model, fast, slow, room_r, frames}), 2D면 {}
var scan_preview: Dictionary = {}
var pending: Dictionary = {}         # key -> SI 값 또는 [lo, hi] (저장 전 바꾼 값)
var page := "list"                   # list | 갈래 id
var _built := false
var _title: Label
var _list: Control
var _branch: Control
var _car_row: ValueRow
var _branch_btns: Array = []
var _list_words: MarginContainer
var _del_btn: Button
var _delete_armed := 0.0
var _parts: Dictionary = {}
var _scroll: ListScroll
var _saved_until := 0.0
var _back_armed := 0.0
var _back_btn: Button
var _rows_box: VBoxContainer
var _rows: Dictionary = {}           # key -> ValueRow
var _save_btn: Button
var _branch_words: MarginContainer
var _name_edit: LineEdit
var _naming := false
var _naming_as_new := false
var _want_id := ""
var _check_seq := 0
var car_wait: WaitMark               # 차 값 읽기 · 복제 · 지우기 · 기본값(제목 옆)
var save_wait: WaitMark              # 저장(누른 단추 자리)
var _car_want := []                  # 기다리는 답 [종류, 요청 op, 값]: 다시 = 같은 요청
var _save_req := {}


func _ready() -> void:
	_build()
	SimLink.data_received.connect(_on_data)


func _build() -> void:
	if _built:
		return
	_built = true
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	Kit.veil(self, 0.50)
	_title = Kit.title(self, Copy.GARAGE_TITLE)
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
	# 첫 화면: 차 + 갈래
	_list = Control.new()
	_list.set_anchors_preset(Control.PRESET_FULL_RECT)
	_list.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_list)
	var col := Kit.column(_list, 260, 0)
	_car_row = Kit.value_row("car", Copy.CAR)
	_car_row.stepped.connect(func(_k, d): _cycle_car(d))
	col.add_child(_car_row)
	col.add_child(Kit.gap(14))
	for b in BRANCHES:
		var w := Kit.word(String(b[1]), 92.0)
		w.add_theme_font_size_override("font_size", 52)
		w.set_meta("id", String(b[0]))
		w.pressed.connect(func(): open_branch(String(b[0])))
		col.add_child(w)
		_branch_btns.append(w)
	Kit.fit_words(_branch_btns)
	col.add_child(Kit.gap(34))
	_list_words = Kit.words([Copy.DUPLICATE, Copy.DELETE, Copy.BACK])
	col.add_child(_list_words)
	_del_btn = Kit.word_button(_list_words, Copy.DELETE)
	Kit.word_button(_list_words, Copy.DUPLICATE).pressed.connect(func():
		_car_req("car", "car_copy", {"id": String(car.get("id", ""))}, Copy.MAKING))
	_del_btn.pressed.connect(_on_delete)
	_back_btn = Kit.word_button(_list_words, Copy.BACK)
	_back_btn.pressed.connect(_leave)
	_parts = Kit.top_right(_list, [[Copy.GARAGE_CHASSIS, "chassis"], ["LiDAR", "lidar"], [Copy.GARAGE_COMPUTE, "compute"]])
	# 갈래
	_branch = Control.new()
	_branch.set_anchors_preset(Control.PRESET_FULL_RECT)
	_branch.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_branch.visible = false
	add_child(_branch)
	_scroll = Kit.list_scroll(_branch, Vector2(Kit.COL_X, 270), Vector2(Kit.COL_W, 720))
	_rows_box = VBoxContainer.new()
	_rows_box.add_theme_constant_override("separation", 6)
	_rows_box.custom_minimum_size = Vector2(Kit.COL_W, 0)
	_rows_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_scroll.add_child(_rows_box)
	var bcol := Kit.column(_branch, 1000, 0)
	bcol.name = "BCol"
	_save_btn = Kit.primary(Copy.SAVE)
	_save_btn.pressed.connect(_on_save)
	bcol.add_child(_save_btn)
	bcol.add_child(Kit.gap(34))
	_branch_words = Kit.words([Copy.GARAGE_SAVE_AS, Copy.GARAGE_DEFAULTS, Copy.BACK])
	bcol.add_child(_branch_words)
	Kit.word_button(_branch_words, Copy.GARAGE_SAVE_AS).pressed.connect(func(): _start_naming(true))
	Kit.word_button(_branch_words, Copy.GARAGE_DEFAULTS).pressed.connect(func():
		_car_req("car_reset", "car_reset", {"id": String(car.get("id", ""))}))
	Kit.word_button(_branch_words, Copy.BACK).pressed.connect(func(): show_list())
	car_wait = WaitMark.make("garage", Vector2.ZERO).beside(_title)
	car_wait.retry_pressed.connect(func():
		if not _car_want.is_empty():
			SimLink.request(String(_car_want[1]), _car_want[2]))
	add_child(car_wait)
	save_wait = WaitMark.make("car_save", Vector2.ZERO).attach(_save_btn)
	save_wait.retry_pressed.connect(func(): if not _save_req.is_empty(): SimLink.request("car_save", _save_req))
	add_child(save_wait)


## 차 값을 묻는다: 답(kind)이 올 때까지 제목 옆 기다림
func _car_req(kind: String, op: String, fields: Dictionary, word: String = Copy.LOADING) -> void:
	_car_want = [kind, op, fields]
	car_wait.begin(word, ["car_get", "car_copy", "car_delete", "car_reset"])
	SimLink.request(op, fields)


## 저장을 보낸다: 누른 단추 자리에 '저장 중'
func _send_save(fields: Dictionary, on: Button) -> void:
	if save_wait.is_waiting():
		return
	_save_req = fields
	save_wait.attach(on)
	save_wait.begin(Copy.SAVING, ["car_save"])
	SimLink.request("car_save", fields)


# ------------------------------------------------------------------ 자료
func open(cat_cars: Array, current: String) -> void:
	_build()
	cars = cat_cars
	_want_id = current if current != "" else (String(cars[0].id) if not cars.is_empty() else "")
	pending.clear()
	show_list()
	if _want_id != "":
		_car_req("car", "car_get", {"id": _want_id})


func _on_data(kind: String, m: Dictionary) -> void:
	match kind:
		"cars":
			if not _car_want.is_empty() and String(_car_want[0]) == "cars":
				car_wait.done()
			cars = m.get("items", [])
			cars_changed.emit()
			_refresh_list()
		"car":
			if not _car_want.is_empty() and String(_car_want[0]) == "car":
				car_wait.done()
			if bool(m.get("saved", false)):
				save_wait.done()
			car = m.get("car", {})
			compat = m.get("compat", {})
			scan_preview = _scan_of(m)
			if bool(m.get("saved", false)):
				pending.clear()
				_saved_until = App.elapsed_s() + 2.0          # 주 버튼 자리에 "저장함"을 잠깐
			_refresh_list()
			if page != "list":
				_build_rows()
			_emit_scene()
		"car_check":
			if int(m.get("seq", -1)) == _check_seq:
				compat = m.get("compat", {})
				_refresh_compat_row()
				var sp := _scan_of(m)
				if sp.hash() != scan_preview.hash():
					scan_preview = sp
					_emit_scene()
		"car_reset":
			if not _car_want.is_empty() and String(_car_want[0]) == "car_reset":
				car_wait.done()
			if String(m.get("id", "")) == String(car.get("id", "")):
				_apply_reset(m.get("values", {}))


static func _scan_of(m: Dictionary) -> Dictionary:
	var v: Variant = m.get("lidar_scan")
	return v if v is Dictionary else {}


func current_id() -> String:
	return String(car.get("id", ""))


func _row_data(key: String) -> Dictionary:
	for b in car.get("branches", []):
		for r in b.rows:
			if String(r.key) == key:
				return r
	return {}


## 지금 값(저장 전 바꾼 값이 있으면 그 값). 숫자(SI) | [lo, hi] | 글
func value_of(key: String) -> Variant:
	if pending.has(key):
		return pending[key]
	var r := _row_data(key)
	if r.is_empty():
		return null
	if r.get("v") == null and r.get("range") != null:
		return r.range
	return r.get("v")


# ------------------------------------------------------------------ 첫 화면
func show_list() -> void:
	page = "list"
	_cancel_naming()
	_list.visible = true
	_branch.visible = false
	_title.text = Copy.GARAGE_TITLE
	_refresh_list()
	_emit_scene()
	if is_inside_tree():
		if _branch_btns.size() > 0:
			(_branch_btns[0] as Button).grab_focus()


func _refresh_list() -> void:
	var name := String(car.get("name", "—"))
	_car_row.set_value(name + (" *" if not pending.is_empty() else ""), cars.size() > 1)
	var parts: Dictionary = car.get("parts", {})
	_parts.chassis.text = String(parts.get("chassis", "—"))
	_parts.lidar.text = String(parts.get("lidar", "—"))
	_parts.compute.text = String(pending.get("compute.model", parts.get("compute", "—")))
	_del_btn.disabled = bool(car.get("builtin", true))
	if _delete_armed <= 0.0:
		_del_btn.text = Copy.DELETE


func _cycle_car(d: int) -> void:
	if cars.is_empty():
		return
	var i := 0
	for k in cars.size():
		if String(cars[k].id) == current_id():
			i = k
	i = (i + d + cars.size()) % cars.size()
	pending.clear()
	_car_req("car", "car_get", {"id": String(cars[i].id)})


## 첫 화면의 뒤로: 저장 안 한 값이 있으면 한 번 더 눌러야 나간다(3 s 안). 버튼 글 = "저장 안 함 · 한 번 더"
func _leave() -> void:
	if pending.is_empty() or (_back_armed > 0.0 and App.elapsed_s() <= _back_armed):
		_back_armed = 0.0
		_back_btn.text = Copy.BACK
		back_pressed.emit()
		return
	_back_armed = App.elapsed_s() + 3.0
	_back_btn.text = Copy.GARAGE_LEAVE


func _process(_dt: float) -> void:
	if not visible:
		return
	if _back_armed > 0.0 and App.elapsed_s() > _back_armed:
		_back_armed = 0.0
		_back_btn.text = Copy.BACK
	if _saved_until > 0.0 and App.elapsed_s() >= _saved_until:
		_saved_until = 0.0
		if page != "list":
			_refresh_rows()


func _on_delete() -> void:
	if bool(car.get("builtin", true)):
		return
	if _delete_armed <= 0.0 or App.elapsed_s() > _delete_armed:
		_delete_armed = App.elapsed_s() + 3.0
		_del_btn.text = Copy.GARAGE_DELETE_CONFIRM
		return
	_delete_armed = 0.0
	_del_btn.text = Copy.DELETE
	var gone := current_id()
	SimLink.request("car_delete", {"id": gone})
	for c in cars:
		if String(c.id) != gone:
			_car_req("car", "car_get", {"id": String(c.id)})
			break


# ------------------------------------------------------------------ 갈래
func open_branch(bid: String) -> void:
	page = bid
	_list.visible = false
	_branch.visible = true
	for b in BRANCHES:
		if String(b[0]) == bid:
			_title.text = String(b[1])
	_build_rows()
	_emit_scene()
	if is_inside_tree():
		for k in _rows:
			(_rows[k] as Control).grab_focus()
			break


func _branch_rows() -> Array:
	for b in car.get("branches", []):
		if String(b.id) == page:
			return b.rows
	return []


func _build_rows() -> void:
	var keep := ""
	var fo := get_viewport().gui_get_focus_owner() if is_inside_tree() else null
	if fo is ValueRow:
		keep = (fo as ValueRow).key
	for c in _rows_box.get_children():
		_rows_box.remove_child(c)
		c.queue_free()
	_rows.clear()
	for r in _branch_rows():
		var row := Kit.value_row(String(r.key), String(r.label))
		row.stepped.connect(func(k, d): step(k, d))
		row.typed.connect(func(k, t): typed(k, t))
		_rows_box.add_child(row)
		_rows[String(r.key)] = row
	if page == "sensors":
		var cr := Kit.value_row("compat", Copy.GARAGE_COMPAT)
		_rows_box.add_child(cr)
		_rows["compat"] = cr
	_refresh_rows()
	if keep != "" and _rows.has(keep) and is_inside_tree():
		(_rows[keep] as Control).grab_focus()


func _refresh_rows() -> void:
	for r in _branch_rows():
		var key := String(r.key)
		var row: ValueRow = _rows.get(key)
		if row == null:
			continue
		var ro := bool(r.readonly)
		row.set_value(text_of(r), not ro)
		row.set_detail(_detail_of(r))
	_refresh_compat_row()
	var dirty := not pending.is_empty()
	var just_saved := not dirty and App.elapsed_s() < _saved_until
	_save_btn.visible = dirty or just_saved
	_save_btn.disabled = just_saved
	_save_btn.text = Copy.GARAGE_SAVED if just_saved else (Copy.SAVE if not bool(car.get("builtin", true)) else Copy.GARAGE_SAVE_NEW)
	Kit.word_button(_branch_words, Copy.GARAGE_SAVE_AS).disabled = false
	_refresh_list()
	_layout_branch()


func _layout_branch() -> void:
	# 줄 수에 맞춰 창 높이(펼친 줄 포함)를 정하고, 주 버튼·보조 낱말을 그 아래 44 / 42에
	var h := 0.0
	for c in _rows_box.get_children():
		h += (c as Control).custom_minimum_size.y + 6.0
	h = minf(h, 660.0)
	_scroll.size = Vector2(Kit.COL_W, h)
	var bcol: Control = _branch.get_node("BCol")
	bcol.position.y = 270.0 + h + (38.0 if _save_btn.visible else 0.0)


func _refresh_compat_row() -> void:
	var cr: ValueRow = _rows.get("compat")
	if cr == null:
		return
	cr.set_value("%d / %d" % [int(compat.get("runnable", 0)), int(compat.get("total", 0))], false)
	var pairs: Array = []
	var names := {}
	for d in SimLink.catalog.get("drivers", []):
		names[String(d.id)] = String(d.name)
	var lv: Dictionary = compat.get("levels", {})
	var why: Dictionary = compat.get("why", {})
	for k in lv:
		var l := String(lv[k])
		if l == "adapt":
			# (M6-S 3단계) 달리되 센서를 바꿔 읽음: 서버가 준 방법(예: 수평 단면 ±5 cm = 3D 점을 2D 1081빔 270°로)
			var rs: Array = why.get(k, [])
			pairs.append([names.get(k, k), String(rs[-1]) if rs.size() > 0 else Copy.GARAGE_3D])
		elif l != "ok":
			pairs.append([names.get(k, k), Copy.GARAGE_NO_PICK if l == "no" else Copy.GARAGE_OUT_RANGE])
	cr.set_detail(pairs)


func text_of(r: Dictionary) -> String:
	var key := String(r.key)
	if not pending.has(key):
		return String(r.text)
	return _fmt(r, pending[key])


func _fmt(r: Dictionary, v: Variant) -> String:
	var kind := String(r.kind)
	if kind in ["text", "preset"]:
		return String(v)
	var unit := String(r.unit)
	var us := "" if unit == "" else (unit if unit == "°" else " " + unit)
	if v is Array:
		return "%s – %s%s" % [_num(r, float(v[0])), _num(r, float(v[1])), us]
	return _num(r, float(v)) + us


func _num(r: Dictionary, si: float) -> String:
	var s := ("%." + str(int(r.dec)) + "f") % (si * float(r.scale))
	return ("−" + s.substr(1)) if s.begins_with("-") else s


## 펼친 줄(이름, 값) 목록. 기종 줄(LiDAR·IMU)은 고른 것(저장 전) · 저장된 것 모두 그 기종의 규격서를 따른다: "출처 규격" +
## "규격서 <문서 이름>"(부품 목록의 pdf), 규격서와 대조하지 못한 기종(no_pdf)은 "출처 규격" + "상태 미확인". 기종을 고르며 딸려
## 바뀐 줄(시야·빔·가림 ...)은 서버가 보낸 그 기종 값의 출처 그대로(차체 가림처럼 정말 가정인 값만 "가정").
## 손으로 바꾼 값(저장 전)만 "출처 가정".
func _detail_of(r: Dictionary) -> Array:
	var key := String(r.key)
	if String(r.kind) == "preset":
		var p := _preset_entry(key, String(value_of(key)))
		if p.has("pdf"):
			return part_source(p)
		if pending.has(key):
			return [[Copy.GARAGE_SRC, Copy.GARAGE_SRC_SPEC]]
	elif pending.has(key):
		return [[Copy.GARAGE_SRC, Copy.GARAGE_SRC_ASSUMED]]
	var out: Array = (r.get("detail", []) as Array).duplicate()
	return out


## 기종 줄의 고를 것 하나(서버 presets의 {name, rows, pdf, verdict}), 없으면 {}
func _preset_entry(key: String, name: String) -> Dictionary:
	var allp = car.get("presets", {})
	var ps: Array = (allp.get(key, []) if allp is Dictionary else []) as Array
	for p in ps:
		if String(p.get("name", "")) == name:
			return p
	return {}


## 부품 하나의 출처 줄: 규격서가 있으면 그 문서 이름(파일 이름에서 .pdf와 내려받은 곳 "_mirror-..."를 뺀 것)
static func part_source(p: Dictionary) -> Array:
	var pdf := String(p.get("pdf", ""))
	if pdf == "" or String(p.get("verdict", "")) == "no_pdf":
		return [[Copy.GARAGE_SRC, Copy.GARAGE_SRC_SPEC], [Copy.GARAGE_SRC_STATE, Copy.GARAGE_SRC_UNCONFIRMED]]
	var doc := pdf.get_file()
	if doc.to_lower().ends_with(".pdf"):
		doc = doc.substr(0, doc.length() - 4)
	var m := doc.find("_mirror-")
	if m > 0:
		doc = doc.substr(0, m)
	return [[Copy.GARAGE_SRC, Copy.GARAGE_SRC_SPEC], [Copy.GARAGE_SRC_SPEC_DOC, doc]]


## 좌우 한 칸(화면 단위의 step). 범위 값이면 가운데에서 시작해 한 값으로.
func step(key: String, d: int) -> void:
	var r := _row_data(key)
	if r.is_empty() or bool(r.readonly):
		return
	var kind := String(r.kind)
	if kind == "preset":
		# 기종 고르기(컴퓨터·LiDAR·IMU, M6-S): 서버가 보낸 고를 것들 중 다음 것. 딸린 줄(추론 시간, 시야·빔·잡음 ...)은 그 기종의 값·출처로
		var allp = car.get("presets", {})
		var ps: Array = (allp.get(key, []) if allp is Dictionary else allp) as Array
		if ps.is_empty():
			return
		var cur := String(value_of(key))
		var i := 0
		for k in ps.size():
			if String(ps[k].name) == cur:
				i = k
		var nxt: Dictionary = ps[(i + d + ps.size()) % ps.size()]
		_put(key, String(nxt.name))
		var rows: Dictionary = nxt.get("rows", {})
		if rows.is_empty() and nxt.has("range"):          # 옛 형식(컴퓨터 기종: 이름 + 추론 시간 가정 범위)
			var inf0 := _row_data("compute.inference")
			if not inf0.is_empty():
				rows = {"compute.inference": {"v": null, "range": nxt.range, "text": _fmt(inf0, nxt.range),
					"detail": [[Copy.GARAGE_SRC, Copy.GARAGE_SRC_ASSUMED]]}}
		for dk in rows:
			pending.erase(String(dk))
			var rr := _row_data(String(dk))
			if rr.is_empty():
				continue
			var nv: Dictionary = rows[dk]
			rr["v"] = nv.get("v")
			rr["range"] = nv.get("range")
			rr["text"] = String(nv.get("text", ""))
			rr["detail"] = nv.get("detail", [])
		_refresh_rows()
		_changed(key)
		return
	var v: Variant = value_of(key)
	var x: float
	if v is Array:
		x = 0.5 * (float(v[0]) + float(v[1]))
	elif v == null:
		x = 0.0
	else:
		x = float(v)
	var sc := float(r.scale)
	var disp := x * sc + float(d) * float(r.step)
	if r.get("lo") != null:
		disp = clampf(disp, float(r.lo), float(r.hi))
	var dec := int(r.dec)
	disp = snappedf(disp, pow(10.0, -dec)) if dec >= 0 else disp
	_put(key, disp / sc)
	_refresh_rows()
	_changed(key)


## 숫자 입력(Enter): 한 값, 또는 범위 값 줄에서 "a-b"
func typed(key: String, text: String) -> void:
	var r := _row_data(key)
	if r.is_empty() or bool(r.readonly):
		return
	var t := text.strip_edges().replace("–", "-").replace("−", "-")
	var sc := float(r.scale)
	var parts := t.split("-", false)
	if String(r.kind) == "range" and parts.size() == 2 and not t.begins_with("-"):
		_put(key, [float(parts[0]) / sc, float(parts[1]) / sc])
	elif t.is_valid_float():
		var disp := float(t)
		if r.get("lo") != null:
			disp = clampf(disp, float(r.lo), float(r.hi))
		_put(key, disp / sc)
	else:
		return
	_refresh_rows()
	_changed(key)


func _put(key: String, v: Variant) -> void:
	pending[key] = v


func _changed(key: String) -> void:
	_emit_scene()
	if page == "sensors" or key.begins_with("lidar.") or key == "compute.control_rate":
		_check_seq += 1
		SimLink.request("car_check", {"id": current_id(), "values": pending.duplicate(), "seq": _check_seq})


func _apply_reset(values: Dictionary) -> void:
	for k in values:
		var r := _row_data(String(k))
		if r.is_empty() or bool(r.readonly):
			continue
		var cur: Variant = r.get("v") if r.get("v") != null else r.get("range")
		if str(cur) != str(values[k]):
			pending[String(k)] = values[k]
		else:
			pending.erase(String(k))
	_refresh_rows()
	_changed("lidar.reset")


# ------------------------------------------------------------------ 저장
func _on_save() -> void:
	if pending.is_empty():
		return
	if bool(car.get("builtin", true)):
		_start_naming(true)
		return
	_send_save({"id": current_id(), "name": String(car.get("name", "")), "values": pending.duplicate(), "as_new": false},
		_save_btn)


func _start_naming(as_new: bool) -> void:
	_naming = true
	_naming_as_new = as_new
	_title.visible = false
	_name_edit.visible = true
	var base := String(car.get("name", Copy.CAR))
	var names: Array = cars.map(func(c): return String(c.name))
	var n := 2
	while names.has("%s %d" % [base, n]):
		n += 1
	_name_edit.text = "%s %d" % [base, n]
	_name_edit.grab_focus()
	_name_edit.select_all()


func _cancel_naming() -> void:
	_naming = false
	if _name_edit != null:
		_name_edit.visible = false
	if _title != null:
		_title.visible = true


func _finish_naming(text: String) -> void:
	_cancel_naming()
	if text.strip_edges() == "":
		return
	save_as(text.strip_edges())


## 자동 흐름·시험용: 이름을 바로 넣고 새 차로 저장
func save_as(name: String) -> void:
	var on: Button = _save_btn if _save_btn.visible else Kit.word_button(_branch_words, Copy.GARAGE_SAVE_AS)
	_send_save({"id": current_id(), "name": name, "values": pending.duplicate(), "as_new": true}, on)
	if is_inside_tree() and _save_btn.visible:
		_save_btn.grab_focus()


func primary_button() -> Button:
	return _save_btn if (page != "list" and _save_btn.visible) else null


func focus_default() -> void:
	if page == "list":
		if _branch_btns.size() > 0:
			(_branch_btns[0] as Button).grab_focus()
	else:
		for k in _rows:
			(_rows[k] as Control).grab_focus()
			return


# ------------------------------------------------------------------ 장면
func _emit_scene() -> void:
	var data := {}
	var num := func(key: String, dflt: float) -> float:
		var v: Variant = value_of(key)
		return float(v) if (v != null and not (v is Array) and not (v is String)) else dflt
	data["mount_x"] = num.call("lidar.mount_x", 0.12555)
	data["mount_z"] = num.call("lidar.mount_z", 0.11)
	data["pitch"] = num.call("lidar.mount_pitch", 0.0)
	data["yaw"] = num.call("lidar.mount_yaw", 0.0)
	data["fov"] = num.call("lidar.fov", 4.712389)
	data["range_max"] = num.call("lidar.range_max", 10.0)
	# (M6-S) 차체 가림(센서 틀 [lo, hi] 구간들), 3D 기종의 종류·상하 시야·채널 수·주사 방식. 줄 이름은 둘 다 읽는다:
	# lidar.type / vfov_min / vfov_max (앱 설계) 또는 서버 2단계의 lidar.kind / fov_v_min / fov_v_max. 줄이 없으면 2D
	var occ: Variant = value_of("lidar.occlusion")
	data["occlusion"] = occ if occ is Array else []
	data["vfov_min"] = num.call("lidar.vfov_min", num.call("lidar.fov_v_min", 0.0))
	data["vfov_max"] = num.call("lidar.vfov_max", num.call("lidar.fov_v_max", 0.0))
	var vf: Variant = value_of("lidar.vfov")                 # 한 줄 범위([lo, hi])로 올 수도 있음
	if vf is Array and (vf as Array).size() == 2 and data.vfov_max - data.vfov_min <= 1e-3:
		data["vfov_min"] = float(vf[0])
		data["vfov_max"] = float(vf[1])
	var tall: bool = data.vfov_max - data.vfov_min > 1e-3
	var pat: Variant = value_of("lidar.pattern")
	data["pattern"] = String(pat) if pat is String else ""
	data["channels"] = num.call("lidar.channels", 1.0 if not tall else (0.0 if data.pattern in ["livox", "mirror"] else 16.0))
	var ty: Variant = value_of("lidar.type")
	if not (ty is String):
		ty = value_of("lidar.kind")
	data["type"] = String(ty) if ty is String else ("3d" if tall else "2d")
	# (M6-S 3단계) 고른 기종의 실제 빔 표 점(서버): 기종 이름이 지금 줄과 같을 때만(바꾼 직후 서버 답이 오기 전엔 그림용 무늬)
	var mdl: Variant = value_of("lidar.model")
	if data.type == "3d" and not scan_preview.is_empty() and mdl is String and String(scan_preview.get("model", "")) == String(mdl):
		data["scan_fast"] = scan_preview.get("fast", PackedFloat32Array())
		data["scan_slow"] = scan_preview.get("slow", PackedFloat32Array())
	var win: Variant = value_of("steering.servo_window")
	data["steer_left"] = float(win[1]) if win is Array else 0.412
	var mode := "garage"
	if page == "steering":
		mode = "garage_steer"
	elif page == "sensors":
		mode = "garage_sensor"
	scene_changed.emit(mode, data)


func is_naming() -> bool:
	return _naming


func _unhandled_input(ev: InputEvent) -> void:
	if not visible:
		return
	if _naming:
		if ev.is_action_pressed("ui_cancel"):
			_cancel_naming()
			if _save_btn.visible:
				_save_btn.grab_focus()
			else:
				focus_default()
			get_viewport().set_input_as_handled()
		return
	if ev.is_action_pressed("ui_cancel"):
		if page != "list":
			show_list()
		else:
			_leave()
		get_viewport().set_input_as_handled()
