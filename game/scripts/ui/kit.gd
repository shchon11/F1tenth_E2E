## 화면 부품을 만드는 곳(round3 SPEC §2·§3 문법 한 벌). 새 화면(코스·편집·일시정지·결과·바퀴 기록)은 이 함수들로
## 왼쪽 기둥(x 60~696)에 세로로 쌓는다. 모양(색·글꼴·크기)은 Look, 자리 숫자는 여기 상수 한 곳.
class_name Kit
extends RefCounted

const COL_X := 60.0
const COL_W := 636.0
const TEXT_X := 96.0
const TITLE_Y := 128.0
const CONTENT_Y := 280.0
const ROW := preload("res://scenes/ui/value_row.tscn")


static func label(text: String, variation: StringName, color: Variant = null) -> Label:
	var l := Label.new()
	l.text = text
	l.theme_type_variation = variation
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	if color != null:
		l.add_theme_color_override("font_color", color)
	return l


## 왼쪽 막(88 % -> 60 % @30 % -> 0 % @56 %)
static func veil(parent: Control, reach: float = 0.56, strength: float = 1.0) -> TextureRect:
	var sh := Shade.new()
	sh.reach = reach
	sh.strength = strength
	sh.set_anchors_preset(Control.PRESET_FULL_RECT)
	parent.add_child(sh)
	return sh


## 위·아래 막(72 % -> 0 %, 300 px)
static func band(parent: Control, top: bool, height: float = 300.0, strength: float = 0.82) -> TextureRect:
	var g := Gradient.new()
	g.offsets = PackedFloat32Array([0.0, 1.0])
	var c := Look.VEIL
	g.colors = PackedColorArray([Color(c, 0.72 * strength), Color(c, 0.0)])
	var gt := GradientTexture2D.new()
	gt.gradient = g
	gt.width = 8
	gt.height = 128
	gt.fill_from = Vector2(0, 0) if top else Vector2(0, 1)
	gt.fill_to = Vector2(0, 1) if top else Vector2(0, 0)
	var tr := TextureRect.new()
	tr.texture = gt
	tr.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	tr.stretch_mode = TextureRect.STRETCH_SCALE
	tr.mouse_filter = Control.MOUSE_FILTER_IGNORE
	if top:
		tr.set_anchors_preset(Control.PRESET_TOP_WIDE)
		tr.offset_bottom = height
	else:
		tr.set_anchors_preset(Control.PRESET_BOTTOM_WIDE)
		tr.offset_top = -height
	parent.add_child(tr)
	return tr


static func title(parent: Control, text: String) -> Label:
	var l := label(text, &"Title")
	l.position = Vector2(TEXT_X, TITLE_Y)
	l.size = Vector2(1100, 90)
	parent.add_child(l)
	return l


static func column(parent: Control, top: float = CONTENT_Y, sep: int = 6) -> VBoxContainer:
	var v := VBoxContainer.new()
	v.position = Vector2(COL_X, top)
	v.size = Vector2(COL_W, 10)
	v.add_theme_constant_override("separation", sep)
	v.mouse_filter = Control.MOUSE_FILTER_IGNORE
	parent.add_child(v)
	return v


## 낱말 목록 줄 하나(L: 높이 108). 띠 폭 = 가장 긴 낱말 + 72, 최소 330 — fit_words로 맞춘다.
static func word(text: String, height: float = 108.0) -> Button:
	var b := Button.new()
	b.text = text
	b.theme_type_variation = &"ListItem"
	b.alignment = HORIZONTAL_ALIGNMENT_LEFT
	b.custom_minimum_size = Vector2(330, height)
	b.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN
	track_lit(b)
	return b


# ------------------------------------------------------------------ 마우스 사용성(12-01)
# 원칙: 마우스를 올리기만 하면 아무것도 바뀌지 않는다(옅은 띠만, 테마의 hover). 목록 줄은 한 번 누름 = 고르기, 두 번 누름·
# Enter·주 버튼 = 그 줄의 일. 고른 줄은 초점이 다른 곳(보조 낱말 등)으로 가도 흰 띠로 남는다(set_selected).

## 목록 줄(고르기 줄): 한 번 누름 = select(고르기) + 초점, 두 번 누름 = activate, Enter = activate(Button.pressed).
## 키보드로 초점이 오면 줄의 focus_entered가 고른다(화면 쪽에서 잇는다). 마우스 누름은 Button이 받지 않게 먹는다(한 번 눌러
## 화면이 바뀌지 않게).
static func pickable(b: Button, activate: Callable, select: Callable = Callable()) -> void:
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	b.gui_input.connect(func(ev: InputEvent):
		if ev is InputEventMouseButton and (ev as InputEventMouseButton).button_index == MOUSE_BUTTON_LEFT:
			var mb := ev as InputEventMouseButton
			if mb.pressed:
				if mb.double_click:
					activate.call()
				else:
					if select.is_valid():
						select.call()
					if not b.has_focus() and b.focus_mode != Control.FOCUS_NONE and b.is_inside_tree():
						b.grab_focus()
			b.accept_event())
	b.pressed.connect(func(): activate.call())


## 고른 줄 표시: buttons 가운데 chosen만 흰 띠(초점이 없어도). chosen = null이면 모두 끔
static func set_selected(buttons: Array, chosen: Variant) -> void:
	for x in buttons:
		if not is_instance_valid(x):
			continue
		var b := x as Button
		b.set_meta("selected", b == chosen)
		refresh_lit(b)


## 흰 띠(초점 모양)를 그릴 줄을 따라간다: 초점이 들고 날 때 다시 칠함
static func track_lit(b: Button) -> void:
	if b.has_meta("lit_tracked"):
		return
	b.set_meta("lit_tracked", true)
	b.focus_entered.connect(func(): refresh_lit(b))
	b.focus_exited.connect(func(): refresh_lit(b))


## 낱말 목록·메뉴 줄(ListItem·MenuItem)의 초점 모양은 흰 띠 + 먹색 글이다. Godot는 마우스가 올라간 줄의 글 색을 hover 색으로
## 그리므로(초점이 있어도) 초점·고른 줄은 hover 모양도 흰 띠 + 먹색으로 덮는다. 고른 줄은 초점과 상관없이 흰 띠.
## "Row" 줄(기록·바퀴 기록)은 고른 줄의 보통 모양을 초점 띠(밝은 띠 + 흰 테)로.
static func refresh_lit(b: Button) -> void:
	if not is_instance_valid(b):
		return
	var t := String(b.theme_type_variation)
	var th := Look.theme()
	var sel := bool(b.get_meta("selected", false))
	var foc := b.has_focus()
	if t in ["ListItem", "MenuItem"]:
		var focus_box: StyleBox = th.get_stylebox(&"focus", StringName(t))
		var ink: Color = th.get_color(&"font_focus_color", StringName(t))
		if sel or foc:
			for k in ["hover", "hover_pressed"]:
				b.add_theme_stylebox_override(k, focus_box)
			for k in ["font_hover_color", "font_hover_pressed_color", "font_pressed_color"]:
				b.add_theme_color_override(k, ink)
		else:
			for k in ["hover", "hover_pressed"]:
				b.remove_theme_stylebox_override(k)
			for k in ["font_hover_color", "font_hover_pressed_color", "font_pressed_color"]:
				b.remove_theme_color_override(k)
		# 고른 줄은 초점이 있어도 보통 모양을 흰 띠로: Godot는 마우스로 얻은 초점의 띠를 그리지 않는다
		# (gui/common/show_focus_state_on_pointer_event)
		if sel:
			if not b.has_meta("base_font_color") and b.has_theme_color_override(&"font_color") \
					and b.get_theme_color(&"font_color") != ink:
				b.set_meta("base_font_color", b.get_theme_color(&"font_color"))     # 화면이 정한 글 색(흐린 줄 등)
			b.add_theme_stylebox_override("normal", focus_box)
			b.add_theme_color_override("font_color", ink)
		else:
			b.remove_theme_stylebox_override("normal")
			if b.has_meta("base_font_color"):
				b.add_theme_color_override("font_color", b.get_meta("base_font_color"))
			elif b.has_theme_color_override(&"font_color") and b.get_theme_color(&"font_color") == ink:
				b.remove_theme_color_override("font_color")
	elif t == "Row":
		if sel:
			var fb: StyleBox = th.get_stylebox(&"focus", &"Row")
			b.add_theme_stylebox_override("normal", fb)
			b.add_theme_stylebox_override("hover", fb)
		else:
			b.remove_theme_stylebox_override("normal")
			b.remove_theme_stylebox_override("hover")
	b.queue_redraw()


## 긴 목록 창(ListScroll)을 parent에 붙인다(오른쪽 가는 막대 포함)
static func list_scroll(parent: Control, pos: Vector2, size: Vector2) -> ListScroll:
	var sc := ListScroll.new()
	sc.position = pos
	sc.size = size
	parent.add_child(sc)
	parent.add_child(sc.bar)
	return sc


static func fit_words(buttons: Array) -> void:
	var w := 330.0
	for b in buttons:
		var f: Font = (b as Button).get_theme_font(&"font")
		var fs: int = (b as Button).get_theme_font_size(&"font_size")
		if f != null:
			w = maxf(w, f.get_string_size((b as Button).text, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x + 72.0)
	for b in buttons:
		(b as Button).custom_minimum_size.x = w


static func value_row(key: String, name: String) -> ValueRow:
	var r: ValueRow = ROW.instantiate()
	r.setup(key, name)
	return r


static func primary(text: String) -> Button:
	var b := Button.new()
	b.text = text
	b.theme_type_variation = &"Primary"
	b.custom_minimum_size = Vector2(COL_W, 112)
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	return b


static func gap(h: float) -> Control:
	var c := Control.new()
	c.custom_minimum_size = Vector2(0, h)
	c.mouse_filter = Control.MOUSE_FILTER_IGNORE
	return c


## 보조 낱말 한 줄(낱말 사이 44). 첫 낱말이 글 시작선(x 96)에 오게 왼쪽 여백 36.
static func words(names: Array) -> MarginContainer:
	var m := MarginContainer.new()
	m.add_theme_constant_override("margin_left", int(TEXT_X - COL_X))
	m.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var h := HBoxContainer.new()
	h.name = "H"
	h.add_theme_constant_override("separation", 44)
	h.mouse_filter = Control.MOUSE_FILTER_IGNORE
	m.add_child(h)
	for n in names:
		var b := Button.new()
		b.text = String(n)
		b.theme_type_variation = &"Word"
		b.name = String(n)
		b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
		h.add_child(b)
	return m


static func word_button(w: Control, text: String) -> Button:
	for c in w.find_children("*", "Button", true, false):
		if (c as Button).name == text or (c as Button).text == text:
			return c
	return null


## 오른쪽 위 띠: [[이름표, 값 Label 이름], ...] -> {이름: 값 Label}
static func top_right(parent: Control, items: Array) -> Dictionary:
	var h := HBoxContainer.new()
	h.set_anchors_preset(Control.PRESET_TOP_RIGHT)
	h.offset_left = -1500
	h.offset_right = -96
	h.offset_top = 62
	h.offset_bottom = 140
	h.alignment = BoxContainer.ALIGNMENT_END
	h.add_theme_constant_override("separation", 64)
	h.mouse_filter = Control.MOUSE_FILTER_IGNORE
	parent.add_child(h)
	var out := {}
	for it in items:
		var v := VBoxContainer.new()
		v.mouse_filter = Control.MOUSE_FILTER_IGNORE
		v.add_theme_constant_override("separation", 2)
		v.add_child(label(String(it[0]), &"Label22"))
		var val := label("—", &"Value30")
		v.add_child(val)
		h.add_child(v)
		out[String(it[1])] = val
		val.set_meta("box", v)
	return out


## 이름표(작게) 위 값(크게) 한 덩어리
static func stat(name: String, value_variation: StringName, name_variation: StringName = &"HudName") -> Array:
	var v := VBoxContainer.new()
	v.mouse_filter = Control.MOUSE_FILTER_IGNORE
	v.add_theme_constant_override("separation", -4)
	v.add_child(label(name, name_variation))
	var val := label("—", value_variation)
	v.add_child(val)
	return [v, val]
