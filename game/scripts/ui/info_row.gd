## 바꿀 수 없는 값 줄(4차 설계 06의 점수 줄, 08의 묶음 줄): 이름표(28/500 t2) + 값(34/700, 오른쪽 끝 x 660). 초점·마우스 없음.
## ValueRow와 달리 화살표 자리를 비워 두지 않는다(값이 기둥 오른쪽 안쪽 선에 붙음).
class_name InfoRow
extends Panel

var key := ""
var _name: Label
var _value: Label


static func make(p_key: String, name_text: String, height: float = 92.0) -> InfoRow:
	var r := InfoRow.new()
	r.key = p_key
	r.mouse_filter = Control.MOUSE_FILTER_IGNORE
	r.focus_mode = Control.FOCUS_NONE
	r.custom_minimum_size = Vector2(Kit.COL_W, height)
	r.add_theme_stylebox_override("panel", StyleBoxEmpty.new())
	var h := HBoxContainer.new()
	h.name = "H"
	h.mouse_filter = Control.MOUSE_FILTER_IGNORE
	h.set_anchors_preset(Control.PRESET_FULL_RECT)
	h.offset_left = 36
	h.offset_right = -36
	r.add_child(h)
	r._name = Kit.label(name_text, &"RowName")
	r._name.name = "Name"
	r._name.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	r._name.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	h.add_child(r._name)
	r._value = Kit.label("—", &"RowValue")
	r._value.name = "Value"
	r._value.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	r._value.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	h.add_child(r._value)
	return r


func set_value(text: String, _can_change: bool = false) -> void:
	_value.text = text


func value_text() -> String:
	return _value.text


## 흐린 줄(t4): 이름·값 모두
func set_faint(on: bool) -> void:
	var c := Color(Look.WHITE, 0.30)
	if on:
		_name.add_theme_color_override("font_color", c)
		_value.add_theme_color_override("font_color", c)
	else:
		_name.remove_theme_color_override("font_color")
		_value.remove_theme_color_override("font_color")
