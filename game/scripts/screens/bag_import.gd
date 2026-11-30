## bag에서 가져오기(round3 15). 쪽 다섯: 고르기 → 가져오는 중 → 결과(목업 15) → 못 잰 것(한 단계 안) / 저장.
## 고르기: "bag" 줄(좌우 = 이 PC의 실차 bag, 확인 = 경로 입력), "찾아보기" = 폴더 고르기 창. 주 버튼 "가져오기".
## 가져오는 중(4차 SPEC §1.5): 서버가 bag_profile을 따로 돌리며 단계(읽기 · 차 값 · 타이어 · LiDAR · 지도 · 정리)를 보낸다.
##   세션 준비와 같은 부품(PrepView): 여섯 단계 줄 + 위 가운데 시계(이름 '가져오기', 지난 시간, 끝난 단계만큼 찬 선) + '그만'.
##   0.3 s 안에 끝나면(곧바로 실패 등) 화면을 바꾸지 않고, 나타나면 적어도 0.6 s. 실패 = 그 단계 줄에 사유 + 까닭 + 다시 · 뒤로.
##   Esc = 그만. bag 목록을 읽는 동안 제목 옆 '읽는 중', 저장하는 동안 주 버튼 자리에 '저장 중'(WaitMark).
## 결과: 지도·차 값·장소 값을 줄마다 값으로, 고른 줄만 범위·상태(측정됨 / 하한만 / 식별 안 됨)·근거를 펼친다(차고와 같은 문법).
##   오른쪽 위 "bag" + 파일 이름. 장면 = 바닥에 놓인 정리한 스캔 지도 + 녹화한 차(출발 자리).
## 저장: 코스(저장 | 저장 안 함) · 차(새 차 | 고른 차에 덮어쓰기 | 저장 안 함) · 장소 값(코스에 붙임 | 붙이지 않음).
##   덮어쓰기는 바뀌는 값을 먼저 보여 주고 한 번 더 눌러야 한다. 이름은 제목 자리에서 받는다(코스 → 차 차례).
## (12-01 사용성) 값 줄은 눌러 고른 뒤에만 휠로 바뀐다. "bag" 줄의 경로 입력 = 두 번 누름·Enter(한 번 누름은 고르기).
##   결과·못 잰 것 목록은 ListScroll(휠로 굴림, 오른쪽 가는 막대). 마우스를 올리기만 하면 아무것도 바뀌지 않는다.
extends Control

signal back_pressed
signal run_with(course_id: String, car_id: String)

var world: Node3D
var page := "pick"
var bags: Array = []
var bag_path := ""
var status: Dictionary = {}
var result: Dictionary = {}
var cars: Array = []
var save := {"course": true, "car": "new", "place": true}
var diff: Dictionary = {}
var saved: Dictionary = {}
var _confirm := false
var _naming := ""
var _names := {"course": "", "car": ""}
var _built := false

var _title: Label
var _name_edit: LineEdit
var _pick: Control
var _bag_row: ValueRow
var _path_edit: LineEdit
var _start_btn: Button
var _run: Control
var _run_rows := {}
var _res: Control
var _res_box: VBoxContainer
var _res_scroll: ListScroll
var _save_btn: Button
var _res_words: MarginContainer
var _miss: Control
var _miss_box: VBoxContainer
var _save: Control
var _save_rows := {}
var _save_go: Button
var _save_words: MarginContainer
var _diff_box: VBoxContainer
var _top := {}
var _dialog: FileDialog
var prep: PrepView
var list_wait: WaitMark              # bag 목록(제목 옆)
var save_wait: WaitMark              # 저장(주 버튼 자리)
var _bag_job := 0
var _bag_t0 := -1.0                  # 가져오기를 누른 시각(0.3 s 문턱), < 0 = 문턱을 넘었거나 아님
var _bag_shown_at := -1.0
var _bag_stage := ""
var _bag_done := {}                  # 끝난 결과를 0.6 s 채운 뒤 보이려고 잠깐 둠
var _last_save := {}
const BAG_ROWS := [Copy.BAG_STEP_READ, Copy.BAG_STEP_CAR, Copy.BAG_STEP_TIRES, Copy.BAG_STEP_LIDAR, Copy.BAG_STEP_MAP,
	Copy.BAG_STEP_WRITE]
const BAG_CODES := {Copy.BAG_STEP_READ: "_read", Copy.BAG_STEP_CAR: "car_values", Copy.BAG_STEP_TIRES: "tires",
	Copy.BAG_STEP_LIDAR: "lidar", Copy.BAG_STEP_MAP: "map", Copy.BAG_STEP_WRITE: "write"}


func _ready() -> void:
	_build()
	SimLink.data_received.connect(_on_data)


func _page_root() -> Control:
	var c := Control.new()
	c.set_anchors_preset(Control.PRESET_FULL_RECT)
	c.mouse_filter = Control.MOUSE_FILTER_IGNORE
	c.visible = false
	add_child(c)
	return c


func _build() -> void:
	if _built:
		return
	_built = true
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	Kit.veil(self, 0.50)
	_title = Kit.title(self, Copy.BAG_TITLE)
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
	_top = Kit.top_right(self, [["bag", "bag"]])
	list_wait = WaitMark.make("bag_list", Vector2.ZERO).beside(_title)
	list_wait.retry_pressed.connect(func(): SimLink.request("bag_list"))
	add_child(list_wait)
	# 고르기
	_pick = _page_root()
	var pc := Kit.column(_pick, 280, 6)
	_bag_row = Kit.value_row("bag", "bag")
	_bag_row.stepped.connect(func(_k, d): _cycle_bag(d))
	_bag_row.pressed.connect(func(): _edit_path())
	pc.add_child(_bag_row)
	_path_edit = LineEdit.new()
	_path_edit.custom_minimum_size = Vector2(Kit.COL_W, 72)
	_path_edit.add_theme_font_override("font", Look.font(600))
	_path_edit.add_theme_font_size_override("font_size", 26)
	_path_edit.add_theme_stylebox_override("normal", ne)
	_path_edit.add_theme_stylebox_override("focus", ne)
	_path_edit.add_theme_color_override("font_color", Look.WHITE)
	_path_edit.visible = false
	_path_edit.text_submitted.connect(func(t):
		bag_path = t.strip_edges()
		_path_edit.visible = false
		_refresh_pick()
		_start_btn.grab_focus())
	pc.add_child(_path_edit)
	pc.add_child(Kit.gap(44))
	_start_btn = Kit.primary(Copy.BAG_TITLE)
	_start_btn.pressed.connect(_on_start)
	pc.add_child(_start_btn)
	pc.add_child(Kit.gap(42))
	var pw := Kit.words([Copy.BAG_BROWSE, Copy.BACK])
	pc.add_child(pw)
	Kit.word_button(pw, Copy.BAG_BROWSE).pressed.connect(_browse)
	Kit.word_button(pw, Copy.BACK).pressed.connect(func(): back_pressed.emit())
	# 가져오는 중: 세션 준비와 같은 준비 표시(단계 줄 + 시계)
	_run = _page_root()
	prep = PrepView.new()
	prep.name = "Prep"
	prep.job_name = "bag"
	prep.clock_name = Copy.BAG_TITLE
	_run.add_child(prep)
	prep._build()
	prep.cancel_pressed.connect(_bag_cancel)
	prep.retry_pressed.connect(_on_start)
	prep.back_pressed.connect(func(): show_page("pick"))
	_run_rows["words"] = prep
	# 결과(목업 15)
	_res = _page_root()
	_res_scroll = Kit.list_scroll(_res, Vector2(Kit.COL_X, 262), Vector2(Kit.COL_W, 560))
	_res_box = VBoxContainer.new()
	_res_box.add_theme_constant_override("separation", 6)
	_res_box.custom_minimum_size = Vector2(Kit.COL_W, 0)
	_res_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_res_scroll.add_child(_res_box)
	var resc := Kit.column(_res, 852, 0)
	_save_btn = Kit.primary(Copy.SAVE)
	_save_btn.pressed.connect(func(): show_page("save"))
	resc.add_child(_save_btn)
	resc.add_child(Kit.gap(42))
	_res_words = Kit.words([Copy.BAG_UNMEASURED, Copy.BACK])
	resc.add_child(_res_words)
	Kit.word_button(_res_words, Copy.BAG_UNMEASURED).pressed.connect(func(): show_page("missing"))
	Kit.word_button(_res_words, Copy.BACK).pressed.connect(func(): show_page("pick"))
	# 못 잰 것
	_miss = _page_root()
	var msc := Kit.list_scroll(_miss, Vector2(Kit.COL_X, 262), Vector2(Kit.COL_W + 300, 700))
	_miss_box = VBoxContainer.new()
	_miss_box.add_theme_constant_override("separation", 2)
	_miss_box.custom_minimum_size = Vector2(Kit.COL_W, 0)
	_miss_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	msc.add_child(_miss_box)
	var mc := Kit.column(_miss, 1000, 0)
	var mw := Kit.words([Copy.BACK])
	mc.add_child(mw)
	Kit.word_button(mw, Copy.BACK).pressed.connect(func(): show_page("result"))
	# 저장
	_save = _page_root()
	var sc := Kit.column(_save, 280, 6)
	for kv in [["course", Copy.COURSE], ["car", Copy.CAR], ["place", Copy.BAG_PLACE_VALUES]]:
		var r := Kit.value_row(kv[0], kv[1])
		r.stepped.connect(_on_save_step)
		sc.add_child(r)
		_save_rows[kv[0]] = r
	_diff_box = VBoxContainer.new()
	_diff_box.add_theme_constant_override("separation", 4)
	_diff_box.visible = false
	sc.add_child(_diff_box)
	sc.add_child(Kit.gap(44))
	_save_go = Kit.primary(Copy.SAVE)
	_save_go.pressed.connect(_on_save)
	sc.add_child(_save_go)
	save_wait = WaitMark.make("bag_save", Vector2.ZERO).attach(_save_go)
	save_wait.retry_pressed.connect(func(): if not _last_save.is_empty(): SimLink.request("bag_save", _last_save))
	_save.add_child(save_wait)
	sc.add_child(Kit.gap(42))
	_save_words = Kit.words([Copy.BAG_DRIVE, Copy.BACK])
	sc.add_child(_save_words)
	Kit.word_button(_save_words, Copy.BAG_DRIVE).pressed.connect(func():
		run_with.emit(String((saved.get("course") if saved.get("course") is Dictionary else {}).get("id", "")),
			String((saved.get("car") if saved.get("car") is Dictionary else {}).get("id", ""))))
	Kit.word_button(_save_words, Copy.BACK).pressed.connect(func(): show_page("result"))
	# 폴더 고르기 창(앱 안 창: 화면 캡처·게임패드에서도 같게)
	_dialog = FileDialog.new()
	_dialog.file_mode = FileDialog.FILE_MODE_OPEN_DIR
	_dialog.access = FileDialog.ACCESS_FILESYSTEM
	_dialog.use_native_dialog = false
	_dialog.title = Copy.BAG_FOLDER
	_dialog.size = Vector2i(1100, 760)
	_dialog.dir_selected.connect(func(d):
		bag_path = d
		_refresh_pick()
		_start_btn.grab_focus())
	add_child(_dialog)


# ------------------------------------------------------------------ 열기·쪽
func open(cat_cars: Array) -> void:
	_build()
	cars = cat_cars
	list_wait.begin(Copy.LOADING, ["bag_list"])
	SimLink.request("bag_list")
	SimLink.request("bag_status")
	show_page("pick" if result.is_empty() else "result")


func show_page(p: String) -> void:
	page = p
	_cancel_naming()
	_pick.visible = p == "pick"
	_run.visible = p == "running"
	_res.visible = p == "result"
	_miss.visible = p == "missing"
	_save.visible = p == "save"
	_title.text = {"missing": Copy.BAG_UNMEASURED, "save": Copy.SAVE}.get(p, Copy.BAG_TITLE)
	(_top.bag.get_meta("box") as Control).visible = p != "pick"
	match p:
		"pick":
			_refresh_pick()
		"running":
			_refresh_run()
		"result":
			_build_result()
			_show_scene()
		"missing":
			_build_missing()
		"save":
			_confirm = false
			diff = {}
			_refresh_save()
	if is_inside_tree():
		focus_default()
	print("TENTH_BAG_PAGE ", p)


func focus_default() -> void:
	match page:
		"pick": _start_btn.grab_focus()
		"running":
			var t := prep.focus_target()
			(t if t != null else prep._stop).grab_focus()
		"result": _save_btn.grab_focus()
		"missing":
			if _miss_box.get_child_count() > 0:
				for c in _miss_box.get_children():
					if c is Button:
						(c as Button).grab_focus()
						return
		"save": _save_go.grab_focus()


func primary_button() -> Button:
	return {"pick": _start_btn, "result": _save_btn, "save": _save_go}.get(page, null)


func is_naming() -> bool:
	return _naming != "" or _path_edit.visible


# ------------------------------------------------------------------ 고르기
func _refresh_pick() -> void:
	_bag_row.set_value(bag_path.get_file() if bag_path != "" else "—", not bags.is_empty())
	_start_btn.disabled = bag_path == "" or String(status.get("state", "")) == "running"


func _cycle_bag(d: int) -> void:
	if bags.is_empty():
		return
	var paths: Array = bags.map(func(b): return String(b.path))
	var i: int = paths.find(bag_path)
	i = (i + d + paths.size()) % paths.size() if i >= 0 else (0 if d > 0 else paths.size() - 1)
	bag_path = String(paths[i])
	_refresh_pick()


func _edit_path() -> void:
	_path_edit.visible = true
	_path_edit.text = bag_path
	_path_edit.grab_focus()
	_path_edit.caret_column = _path_edit.text.length()


func _browse() -> void:
	var start := bag_path.get_base_dir() if bag_path != "" else ""
	if start == "" and not bags.is_empty():
		start = String(bags[0].path).get_base_dir()
	if start != "":
		_dialog.current_dir = start
	_dialog.popup_centered()


## 자동 흐름·시험용: 경로를 바로 넣는다
func choose(path: String) -> void:
	bag_path = path
	_refresh_pick()


func _on_start() -> void:
	if bag_path == "" or (_bag_t0 >= 0.0 and page == "pick"):
		return
	result = {}
	saved = {}
	_bag_done = {}
	SimLink.request("bag_start", {"path": bag_path})
	status = {"state": "running", "stage": Copy.BAG_STEP_READ, "seconds": 0.0, "name": bag_path.get_file()}
	_top.bag.text = bag_path.get_file()
	if world != null:                       # 앞 화면의 코스를 치우고 빈 바닥(지도는 다 읽은 뒤에 놓는다)
		world.build_blank(Rect2(-6, -4, 12, 8))
		world.set_camera("overview", true)
	_prep_start(0.0)
	if page == "running":
		_bag_t0 = -1.0                      # 실패 뒤 '다시': 이미 보이는 채로 다시 센다
		_bag_shown_at = App.elapsed_s()
	else:
		_bag_t0 = App.elapsed_s()           # 0.3 s 문턱: 그 안에 끝나면 화면을 바꾸지 않는다


## 준비 표시 시작: 여섯 단계 줄(지난번 시간 기록이 없어 칸은 똑같이 나누고 끝난 단계만 채운다)
func _prep_start(seconds: float) -> void:
	_bag_job += 1
	_bag_stage = ""
	var now := App.elapsed_s()
	prep.begin(now - seconds)
	var ex: Array = []
	for r in BAG_ROWS:
		ex.append({"code": BAG_CODES[r], "stage": r, "row": r, "dt": 0.0})
	prep.on_stage({"job": "bag", "id": _bag_job, "code": "job", "state": "start", "expect": ex, "values": {}}, now)


func _prep_stage(st: String) -> void:
	if st == _bag_stage or not BAG_CODES.has(st):
		return
	_bag_stage = st
	prep.on_stage({"job": "bag", "id": _bag_job, "code": BAG_CODES[st], "stage": st, "row": st, "state": "start"}, App.elapsed_s())


func _prep_show() -> void:
	_bag_t0 = -1.0
	_bag_shown_at = App.elapsed_s()
	show_page("running")
	prep.appear()


## 그만(낱말·Esc): 서버에 그만두게 하고 고르기로
func _bag_cancel() -> void:
	SimLink.request("bag_cancel")
	_bag_t0 = -1.0
	prep.hide_now()
	show_page("pick")


func _process(_dt: float) -> void:
	if _bag_t0 >= 0.0 and App.elapsed_s() - _bag_t0 >= WaitMark.SHOW_S and String(status.get("state", "")) == "running":
		_prep_show()
	if not _bag_done.is_empty() and App.elapsed_s() >= float(_bag_done.at):
		_bag_done = {}
		if visible and page in ["running", "pick"]:
			prep.hide_now()
			show_page("result")


# ------------------------------------------------------------------ 서버 답
func _on_data(kind: String, m: Dictionary) -> void:
	match kind:
		"bag_list":
			list_wait.done()
			bags = m.get("items", [])
			if bag_path == "" and not bags.is_empty():
				bag_path = String(bags[0].path)
			if page == "pick":
				_refresh_pick()
		"bag_status":
			status = m
			var st := String(m.get("state", ""))
			if String(m.get("name", "")) != "":
				_top.bag.text = String(m.get("name", ""))
			if st == "running":
				if page == "pick" and visible and _bag_t0 < 0.0:
					_prep_start(float(m.get("seconds", 0.0)))   # 다시 들어옴: 서버가 이미 가져오는 중
					_prep_show()
				_refresh_run()
			elif st == "done" and m.has("result"):
				var first := result.is_empty()
				result = m.result
				if first and visible and page in ["running", "pick"]:
					prep.on_stage({"job": "bag", "id": _bag_job, "code": "job", "state": "end", "ok": true}, App.elapsed_s())
					_bag_t0 = -1.0
					# 준비 표시가 나타났으면 0.6 s를 채운 뒤 결과(4차 SPEC §1.1)
					var at := _bag_shown_at + WaitMark.MIN_S if page == "running" else App.elapsed_s()
					_bag_done = {"at": at}
			elif st == "failed":
				var was_waiting := _bag_t0 >= 0.0 or page == "running"     # 이 화면에서 기다리던 일의 실패만(옛 실패는 그대로 둠)
				_bag_t0 = -1.0
				if visible and was_waiting and not prep.failed():
					var cur := _bag_stage if _bag_stage != "" else Copy.BAG_STEP_READ
					prep.on_stage({"job": "bag", "id": _bag_job, "code": "job", "state": "end", "ok": false,
						"error": String(m.get("error", "")), "failed": {"code": BAG_CODES.get(cur, ""), "stage": cur, "row": cur}},
						App.elapsed_s())
					if page != "running":
						_bag_shown_at = App.elapsed_s()
						show_page("running")
						prep.appear()
					prep._retry.grab_focus()
				print("TENTH_UI_ERROR bag ", String(m.get("error", "")))
		"bag_diff":
			diff = m
			_refresh_save()
		"bag_saved":
			save_wait.done()
			saved = m
			_confirm = false
			print("TENTH_BAG_SAVED ", JSON.stringify(m))
			_refresh_save()
		"cars":
			cars = m.get("items", [])
			if page == "save":
				_refresh_save()


func _refresh_run() -> void:
	_prep_stage(String(status.get("stage", "")))


# ------------------------------------------------------------------ 결과
func _row(r: Dictionary) -> ValueRow:
	var v := Kit.value_row(String(r.get("key", "")), String(r.get("label", "")))
	v.set_value(String(r.get("text", "—")), false)
	var det := []
	for p in r.get("detail", []):
		det.append([String(p[0]), String(p[1])])
	v.set_detail(det)
	return v


func _group(text: String) -> Control:
	var m := MarginContainer.new()
	m.add_theme_constant_override("margin_left", int(Kit.TEXT_X - Kit.COL_X))
	m.add_theme_constant_override("margin_top", 18)
	m.mouse_filter = Control.MOUSE_FILTER_IGNORE
	m.add_child(Kit.label(text, &"Label22"))
	return m


func _build_result() -> void:
	for c in _res_box.get_children():
		c.queue_free()
	if result.is_empty():
		return
	for r in result.get("rows_map", []):
		_res_box.add_child(_row(r))
	_res_box.add_child(_group(Copy.CAR))
	for r in result.get("rows_car", []):
		_res_box.add_child(_row(r))
	_res_box.add_child(_group(Copy.BAG_PLACE))
	for r in result.get("rows_place", []):
		_res_box.add_child(_row(r))
	_top.bag.text = String(result.get("bag", ""))


## 장면: 정리한 스캔 지도(차로 바닥 + 막힌 칸 벽) + 녹화한 차(출발 자리)
func _show_scene() -> void:
	if world == null or result.is_empty():
		return
	var mp: Dictionary = result.get("map", {})
	var b: Array = mp.get("bounds", [])
	if b.size() != 4:
		return
	# 스캔 벽 = 밝은 가는 관(목업 15: 바닥에 놓인 스캔 지도의 밝은 테두리)
	var tubes := []
	for w in result.get("walls", []):
		var xy: PackedFloat32Array = w.get("xy", PackedFloat32Array())
		var r := PackedFloat32Array()
		r.resize(xy.size() / 2)
		r.fill(0.035)
		tubes.append({"xy": xy, "r": r, "closed": bool(w.get("closed", false))})
	world.build_preview({"course": "_bag", "geom_key": "_bag:%s" % String(result.get("bag", "")), "hoses": tubes,
		"walls_poly": [], "outline": [], "lane": result.get("lane", {}), "bounds": b,
		"length_m": float(mp.get("length_m", 0.0)), "duct_height": 0.12, "centerline": PackedFloat32Array(), "boxes": [],
		"start": result.get("start", {})})
	world.edit_hoses(false)
	world.set_camera("overview", true)


func _build_missing() -> void:
	for c in _miss_box.get_children():
		c.queue_free()
	var ms: Dictionary = result.get("missing", {})
	for grp in [["fixable", Copy.BAG_MORE_REC], ["not_from_driving", Copy.BAG_NOT_DRIVING]]:
		var items: Array = ms.get(grp[0], [])
		if items.is_empty():
			continue
		_miss_box.add_child(_group(String(grp[1])))
		for it in items:
			_miss_box.add_child(_miss_item(String(it.get("item", "")), String(it.get("why", "")) if grp[0] == "fixable" else String(it.get("how", ""))))


## 못 잰 것 한 줄: 이름(값 자리 없음), 고르면 그 아래에 까닭·재는 법(줄바꿈)
func _miss_item(name: String, why: String) -> Button:
	var b := Button.new()
	b.theme_type_variation = &"Row"
	b.custom_minimum_size = Vector2(Kit.COL_W + 300, 64)
	b.alignment = HORIZONTAL_ALIGNMENT_LEFT
	var v := VBoxContainer.new()
	v.mouse_filter = Control.MOUSE_FILTER_IGNORE
	v.position = Vector2(36, 12)
	v.size = Vector2(Kit.COL_W + 230, 40)
	v.add_theme_constant_override("separation", 4)
	var l := Kit.label(name, &"RowName")
	v.add_child(l)
	var w := Kit.label(why, &"Label22")
	w.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	w.custom_minimum_size = Vector2(Kit.COL_W + 220, 0)
	w.visible = false
	v.add_child(w)
	b.add_child(v)
	var sync := func():
		var on := b.has_focus()
		w.visible = on
		l.add_theme_color_override("font_color", Look.WHITE if on else Look.DIM)
		b.custom_minimum_size.y = 64 + (w.get_line_count() * 30 + 6 if on else 0)
	b.focus_entered.connect(sync)
	b.focus_exited.connect(sync)
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	return b


# ------------------------------------------------------------------ 저장
func _car_choices() -> Array:
	var out: Array = ["new"]
	for c in cars:
		out.append(String(c.id))
	out.append("none")
	return out


func _car_name(cid: String) -> String:
	for c in cars:
		if String(c.id) == cid:
			return String(c.name)
	return cid


func _on_save_step(key: String, d: int) -> void:
	if not saved.is_empty():
		return
	match key:
		"course":
			save.course = not bool(save.course)
		"place":
			save.place = not bool(save.place)
		"car":
			var ch := _car_choices()
			var i := ch.find(String(save.car))
			save.car = ch[(maxi(i, 0) + d + ch.size()) % ch.size()]
			diff = {}
			if not (String(save.car) in ["new", "none"]):
				SimLink.request("bag_diff", {"car": String(save.car)})
	_confirm = false
	_refresh_save()


func _refresh_save() -> void:
	var done := not saved.is_empty()
	var has_map := bool((result.get("map", {}) as Dictionary).get("ok", false))
	if done:
		var c: Variant = saved.get("course")
		var k: Variant = saved.get("car")
		_save_rows.course.set_value(String(c.name) if c is Dictionary else Copy.BAG_NO_SAVE, false)
		_save_rows.car.set_value(String(k.name) if k is Dictionary else Copy.BAG_NO_SAVE, false)
		_save_rows.place.set_value(Copy.BAG_ATTACH if bool(save.place) and c is Dictionary else Copy.BAG_NO_ATTACH, false)
	else:
		_save_rows.course.set_value((Copy.SAVE if bool(save.course) else Copy.BAG_NO_SAVE) if has_map else Copy.BAG_NO_MAP, has_map)
		var car := String(save.car)
		_save_rows.car.set_value(Copy.BAG_NEW_CAR if car == "new" else (Copy.BAG_NO_SAVE if car == "none"
			else Copy.BAG_OVERWRITE_X % _car_name(car)))
		_save_rows.place.set_value(Copy.BAG_ATTACH if bool(save.place) else Copy.BAG_NO_ATTACH, bool(save.course) and has_map)
	# 덮어쓰기: 바뀌는 값
	for c in _diff_box.get_children():
		c.queue_free()
	var over := not done and not (String(save.car) in ["new", "none"])
	_diff_box.visible = over and not diff.is_empty()
	if _diff_box.visible:
		for r in diff.get("rows", []):
			var row := Kit.value_row("d_" + String(r.key), String(r.label))
			row.custom_minimum_size.y = 64
			row.focus_mode = Control.FOCUS_NONE
			row.set_value("%s → %s" % [String(r.old), String(r.new)], false)
			_diff_box.add_child(row)
		if bool(diff.get("builtin", false)):
			_save_go.disabled = true
	_save_go.disabled = done or (over and (diff.is_empty() or bool(diff.get("builtin", false)))) or \
		(not bool(save.course) or not has_map) and String(save.car) == "none"
	_save_go.text = Copy.BAG_OVERWRITE if _confirm else Copy.SAVE
	Kit.word_button(_save_words, Copy.BAG_DRIVE).disabled = not (done and saved.get("course") is Dictionary)
	(_save_rows.place as Control).visible = has_map


func _on_save() -> void:
	if not saved.is_empty() or _save_go.disabled:
		return
	var over := not (String(save.car) in ["new", "none"])
	if over and not _confirm:
		_confirm = true                     # 덮어쓰기는 확인 한 번
		_refresh_save()
		return
	_names = {"course": "", "car": ""}
	if bool(save.course) and bool((result.get("map", {}) as Dictionary).get("ok", false)):
		_start_naming("course", String(result.get("place_code", "")) if String(result.get("place_code", "")) != "" else "")
	elif String(save.car) == "new":
		_start_naming("car", _default_car_name())
	else:
		_send_save()


func _default_car_name() -> String:
	var base := String(cars[0].name) if not cars.is_empty() else Copy.CAR
	var stamp := String(result.get("bag", "")).substr(0, 15)
	return "%s %s" % [base, stamp]


func _start_naming(which: String, text: String) -> void:
	_naming = which
	_title.visible = false
	_name_edit.visible = true
	_name_edit.text = text
	_name_edit.grab_focus()
	if _name_edit.has_method("edit"):
		_name_edit.edit()
	_name_edit.select_all()


func _cancel_naming() -> void:
	_naming = ""
	if _name_edit:
		_name_edit.visible = false
	if _title:
		_title.visible = true


func _finish_naming(text: String) -> void:
	var which := _naming
	_cancel_naming()
	if text.strip_edges() == "":
		focus_default()
		return
	_names[which] = text.strip_edges()
	if which == "course" and String(save.car) == "new":
		# 제출 신호 안에서 바로 다시 받으면 LineEdit이 편집 상태로 돌아가지 않는다(Enter가 제출이 아니라 편집 시작이 됨): 다음 틀에
		call_deferred("_start_naming", "car", _default_car_name())
		return
	_send_save()


## 자동 흐름용: 이름을 바로 넣어 저장
func save_as(course_name: String, car_name: String) -> void:
	_names = {"course": course_name, "car": car_name}
	_send_save()


func _send_save() -> void:
	var m := {"place": bool(save.place) and bool(save.course)}
	if bool(save.course) and String(_names.course) != "":
		m["course_name"] = String(_names.course)
	var car := String(save.car)
	if car == "new":
		m["car"] = {"mode": "new", "id": String(cars[0].id) if not cars.is_empty() else "", "name": String(_names.car)}
	elif car != "none":
		m["car"] = {"mode": "overwrite", "id": car, "name": _car_name(car)}
	_last_save = m
	save_wait.begin(Copy.SAVING, ["bag_save"])
	SimLink.request("bag_save", m)
	_save_go.grab_focus()


func _unhandled_input(ev: InputEvent) -> void:
	if not visible:
		return
	if _naming != "":
		if ev.is_action_pressed("ui_cancel"):
			_cancel_naming()
			focus_default()
			get_viewport().set_input_as_handled()
		return
	if ev.is_action_pressed("ui_cancel"):
		if _path_edit.visible:
			_path_edit.visible = false
			_bag_row.grab_focus()
		elif page in ["missing", "save"]:
			show_page("result")
		elif page == "result":
			show_page("pick")
		elif page == "running":
			if prep.failed():
				show_page("pick")              # 실패 뒤 Esc = 뒤로
			else:
				_bag_cancel()                  # 가져오는 중 Esc = 그만(4차 SPEC §6)
		else:
			back_pressed.emit()
		if is_inside_tree():
			get_viewport().set_input_as_handled()
