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
	return b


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
		b.mouse_entered.connect(func(): if not b.disabled: b.grab_focus())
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
