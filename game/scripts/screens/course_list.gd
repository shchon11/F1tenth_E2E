## 코스 고르기(round3 13): 왼쪽 낱말 목록(대회 코스 이름), 오른쪽 위 길이·최소 폭·크기, 장면 = 고른 코스 전체.
## 위·아래로 초점을 옮기거나 줄을 한 번 누르면 그 코스를 고른다(장면과 값이 바뀜). 마우스를 올리기만 하면 아무것도 바뀌지 않는다
## (12-01 사용성: 아래 "편집"으로 마우스를 옮기는 동안 고른 코스가 바뀌던 것). 그 코스로 달리기 = 주 버튼 "달리기"·Enter·
## 두 번 누름. 보조 낱말: 편집(고른 코스) / 새로 만들기 / bag에서 가져오기 / 뒤로(M4). 사용자가 만든 코스(그린 코스·고친 코스·자동 생성·bag에서 가져온 지도)는 대회 코스 뒤에
## "만든 코스" 이름표 아래 따로 묶는다(새것이 위).
## 코스가 많아져도(15~30개) 쓰게: 연도 내림차순(이름의 연도), 5개 넘으면 줄을 M(92 px)으로 줄이고 6줄 창(ListScroll: 휠로
## 굴림, 오른쪽 가는 막대, 고른 줄을 따라감). 좌·우 = 앞·뒤 연도의 첫 코스로 건너뜀, PageUp/PageDown = 5개씩.
extends Control

signal picked(course_id: String)
signal edit_pressed(course_id: String)
signal new_pressed
signal bag_pressed
signal back_pressed
signal focus_course(course_id: String)

var courses: Array = []
var buttons: Array = []
var current := ""
var _focused := ""
var _vals := {}
var _list: VBoxContainer
var _scroll: ListScroll
var _words: MarginContainer
var _go: Button
const WINDOW_ROWS := 6


var _built := false


func _ready() -> void:
	_build()


## 부품 만들기(시험이 트리 밖에서 불러도 되게 한 번만)
func _build() -> void:
	if _built:
		return
	_built = true
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	Kit.veil(self, 0.52)
	Kit.title(self, Copy.COURSE)
	_scroll = Kit.list_scroll(self, Vector2(Kit.COL_X, 286), Vector2(Kit.COL_W, 540))
	_list = VBoxContainer.new()
	_list.add_theme_constant_override("separation", 0)
	_list.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_scroll.add_child(_list)
	var col := Kit.column(self, 860, 0)
	col.name = "BCol"
	_go = Kit.primary(Copy.COURSES_DRIVE)
	_go.pressed.connect(func(): if _focused != "": picked.emit(_focused))
	col.add_child(_go)
	col.add_child(Kit.gap(36))
	_words = Kit.words([Copy.COURSES_EDIT, Copy.COURSES_NEW, Copy.COURSES_BAG, Copy.BACK])
	col.add_child(_words)
	Kit.word_button(_words, Copy.COURSES_NEW).pressed.connect(func(): new_pressed.emit())
	Kit.word_button(_words, Copy.COURSES_BAG).pressed.connect(func(): bag_pressed.emit())
	Kit.word_button(_words, Copy.COURSES_EDIT).pressed.connect(func(): edit_pressed.emit(_focused))
	Kit.word_button(_words, Copy.BACK).pressed.connect(func(): back_pressed.emit())
	_vals = Kit.top_right(self, [[Copy.COURSE_LENGTH, "length"], [Copy.COURSE_MIN_WIDTH, "width"], [Copy.COURSE_SIZE, "size"]])


static func year_of(name: String) -> int:
	var re := RegEx.new()
	re.compile("(19|20)\\d\\d")
	var m := re.search(name)
	return int(m.get_string()) if m else 0


func bind(p_courses: Array, p_current: String) -> void:
	_build()
	var ev: Array = p_courses.filter(func(c): return not bool(c.get("user", false)))
	var us: Array = p_courses.filter(func(c): return bool(c.get("user", false)))
	ev.sort_custom(func(a, b):
		var ya := year_of(String(a.name))
		var yb := year_of(String(b.name))
		return ya > yb if ya != yb else String(a.name) < String(b.name))
	courses = ev + us                    # 사용자 코스는 서버 순서(새것이 위)
	current = p_current
	for b in buttons:
		b.queue_free()
	buttons.clear()
	for c in _list.get_children():
		if c is MarginContainer:
			c.queue_free()
	var many := courses.size() > 5
	var row_h := 92.0 if many else 108.0
	for c in courses:
		if not us.is_empty() and c == us[0]:
			# 묶음 이름표(작게, 흐리게): 대회 코스와 사용자가 만든 코스를 섞지 않는다
			var m := MarginContainer.new()
			m.name = "UserGroup"
			m.add_theme_constant_override("margin_left", int(Kit.TEXT_X - Kit.COL_X))
			m.add_theme_constant_override("margin_top", 26)
			m.mouse_filter = Control.MOUSE_FILTER_IGNORE
			m.add_child(Kit.label(Copy.COURSES_MINE, &"Label22"))
			_list.add_child(m)
		var b := Kit.word(String(c.name), row_h)
		if many:
			b.add_theme_font_size_override("font_size", 52)
		b.set_meta("id", String(c.id))
		Kit.pickable(b, func(): picked.emit(String(c.id)), func(): _on_focus(String(c.id)))
		b.focus_entered.connect(func(): _on_focus(String(c.id)))
		_list.add_child(b)
		buttons.append(b)
	Kit.fit_words(buttons)
	# 띠는 기둥(폭 636) 안에서 끝난다: 긴 이름(PNU-HYUNSONG Championship 2025 등, 19개 코스)은 글자를 줄여 넣는다(11-29:
	# 띠가 1000 px까지 늘어 장면의 코스를 가렸다)
	for b in buttons:
		var bt := b as Button
		var f: Font = bt.get_theme_font(&"font")
		var fs: int = bt.get_theme_font_size(&"font_size")
		while f != null and fs > 30 and f.get_string_size(bt.text, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x + 72.0 > Kit.COL_W:
			fs -= 2
		bt.add_theme_font_size_override("font_size", fs)
		bt.custom_minimum_size.x = Kit.COL_W if many else minf(bt.custom_minimum_size.x, Kit.COL_W)
	var shown := mini(buttons.size(), WINDOW_ROWS if many else 5)
	_scroll.size = Vector2(Kit.COL_W, row_h * shown)
	(_words.get_parent() as Control).position.y = 286 + row_h * shown + 42
	# 다시 들어오면(목록을 새로 지음) 고른 코스는 지금 코스
	_focused = ""
	for b in buttons:
		if String(b.get_meta("id")) == current:
			_on_focus(current)
	_mark()


func focus_default() -> void:
	for b in buttons:
		if String(b.get_meta("id")) == current:
			b.grab_focus()
			return
	if buttons.size() > 0:
		buttons[0].grab_focus()


func _on_focus(cid: String) -> void:
	if cid == _focused:
		return
	_focused = cid
	_mark()
	_vals.length.text = "—"
	_vals.width.text = "—"
	_vals.size.text = "—"
	focus_course.emit(cid)


## 서버 미리 보기(preview)의 재는 값
func set_stats(cid: String, st: Dictionary) -> void:
	if cid != _focused or st.is_empty():
		return
	_vals.length.text = "%.1f m" % float(st.get("length_m", 0.0))
	_vals.width.text = "%.2f m" % float(st.get("min_width_m", 0.0))
	var sz: Array = st.get("size_m", [0, 0])
	_vals.size.text = "%.1f × %.1f m" % [float(sz[0]), float(sz[1])]


func focused_id() -> String:
	return _focused


## 고른 코스 줄만 흰 띠(초점이 "편집" 같은 보조 낱말로 가도 남음)
func _mark() -> void:
	var chosen: Button = null
	for b in buttons:
		if String(b.get_meta("id")) == _focused:
			chosen = b
	Kit.set_selected(buttons, chosen)
	if _go != null:
		_go.disabled = _focused == ""


func primary_button() -> Button:
	return _go


func _focused_index() -> int:
	for i in buttons.size():
		if (buttons[i] as Button).has_focus():
			return i
	return -1


## 앞(d < 0) 또는 뒤(d > 0) 연도의 첫 코스로
func jump_year(d: int) -> void:
	var i := _focused_index()
	if i < 0 or buttons.is_empty():
		return
	var y := year_of(String(courses[i].name))
	var j := i
	while j + d >= 0 and j + d < courses.size() and year_of(String(courses[j + d].name)) == y:
		j += d
	j += d
	if j < 0 or j >= courses.size():
		return
	# 그 연도의 첫 코스
	var y2 := year_of(String(courses[j].name))
	while j - 1 >= 0 and year_of(String(courses[j - 1].name)) == y2:
		j -= 1
	buttons[j].grab_focus()


func _unhandled_input(ev: InputEvent) -> void:
	if not visible:
		return
	if ev.is_action_pressed("ui_cancel"):
		back_pressed.emit()
		get_viewport().set_input_as_handled()
	elif _focused_index() >= 0 and (ev.is_action_pressed("ui_right") or ev.is_action_pressed("edit_rot_right")):
		jump_year(1)
		get_viewport().set_input_as_handled()
	elif _focused_index() >= 0 and (ev.is_action_pressed("ui_left") or ev.is_action_pressed("edit_rot_left")):
		jump_year(-1)
		get_viewport().set_input_as_handled()
	elif _focused_index() >= 0 and ev is InputEventKey and (ev as InputEventKey).pressed and (ev as InputEventKey).keycode in [KEY_PAGEDOWN, KEY_PAGEUP]:
		var i := clampi(_focused_index() + (5 if (ev as InputEventKey).keycode == KEY_PAGEDOWN else -5), 0, buttons.size() - 1)
		buttons[i].grab_focus()
		get_viewport().set_input_as_handled()
