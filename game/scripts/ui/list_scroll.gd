## 긴 목록의 창(12-01 사용성). 줄이 창보다 많을 때:
## - 휠 = 목록 굴리기. 고르지 않은 줄 위에서도 굴린다(값 줄은 눌러 고른 뒤에만 휠로 값이 바뀐다: ValueRow). 목록 끝에서도
##   휠을 먹어 화면 뒤(카메라 등)로 새지 않는다.
## - 오른쪽에 가는 막대 = 지금 보이는 자리. 막대를 누르거나 끌어 옮길 수 있다. 목록이 창 안에 다 들면 그리지 않는다.
## - 고른 줄(초점)이 창 밖으로 가면 창이 따라간다(follow_focus).
## 막대는 창의 형제 노드(창 오른쪽 BAR_GAP 밖): 줄 띠 위에 겹쳐 그리지 않는다. Kit.list_scroll이 둘을 함께 붙인다.
class_name ListScroll
extends ScrollContainer

const WHEEL_STEP := 72.0
const BAR_GAP := 6.0
const BAR_W := 18.0                 # 누르는 자리 폭(그리는 선은 4 px)
const LINE_W := 4.0

var bar: Control
var _drag := false


func _init() -> void:
	horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	vertical_scroll_mode = ScrollContainer.SCROLL_MODE_SHOW_NEVER
	follow_focus = true
	mouse_filter = Control.MOUSE_FILTER_PASS
	bar = Control.new()
	bar.name = "ScrollBarLine"
	bar.mouse_filter = Control.MOUSE_FILTER_STOP
	bar.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	bar.draw.connect(_draw_bar)
	bar.gui_input.connect(_bar_input)
	item_rect_changed.connect(_place_bar)
	visibility_changed.connect(_place_bar)


func _ready() -> void:
	get_v_scroll_bar().value_changed.connect(func(_v): bar.queue_redraw())
	get_v_scroll_bar().changed.connect(_place_bar)
	_place_bar()


## 목록이 창보다 긴가
func is_long() -> bool:
	var vb := get_v_scroll_bar()
	return vb.max_value - vb.page > 1.0


func scroll_by(dy: float) -> void:
	scroll_vertical = int(round(scroll_vertical + dy))
	bar.queue_redraw()


func _gui_input(ev: InputEvent) -> void:
	if ev is InputEventMouseButton:
		var mb := ev as InputEventMouseButton
		if mb.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN, MOUSE_BUTTON_WHEEL_LEFT, MOUSE_BUTTON_WHEEL_RIGHT]:
			if mb.pressed and mb.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN]:
				var f := mb.factor if mb.factor > 0.0 else 1.0
				scroll_by((-1.0 if mb.button_index == MOUSE_BUTTON_WHEEL_UP else 1.0) * WHEEL_STEP * f)
			accept_event()               # 끝에서도 먹는다(화면 뒤로 새지 않게)


func _place_bar() -> void:
	if bar == null:
		return
	bar.position = position + Vector2(size.x + BAR_GAP, 0.0)
	bar.size = Vector2(BAR_W, size.y)
	bar.visible = visible and is_long()
	bar.queue_redraw()


func _draw_bar() -> void:
	if not is_long():
		return
	var vb := get_v_scroll_bar()
	var h := bar.size.y
	var x := (BAR_W - LINE_W) * 0.5
	bar.draw_rect(Rect2(x, 0.0, LINE_W, h), Color(Look.WHITE, 0.10))
	var span := maxf(vb.max_value, 1.0)
	var th := maxf(h * vb.page / span, 28.0)
	var ty := (h - th) * clampf(vb.value / maxf(vb.max_value - vb.page, 1.0), 0.0, 1.0)
	bar.draw_rect(Rect2(x, ty, LINE_W, th), Color(Look.WHITE, 0.55 if not _drag else 0.85))


func _bar_input(ev: InputEvent) -> void:
	if ev is InputEventMouseButton:
		var mb := ev as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT:
			_drag = mb.pressed
			if mb.pressed:
				_seek_bar(mb.position.y)
			bar.queue_redraw()
			bar.accept_event()
		elif mb.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN]:
			_gui_input(ev)
			bar.accept_event()
	elif ev is InputEventMouseMotion and _drag and ((ev as InputEventMouseMotion).button_mask & MOUSE_BUTTON_MASK_LEFT) != 0:
		_seek_bar((ev as InputEventMouseMotion).position.y)
		bar.accept_event()


## 막대 위 y(막대 좌표) -> 그 자리가 창 가운데에 오게
func _seek_bar(y: float) -> void:
	var vb := get_v_scroll_bar()
	var f := clampf(y / maxf(bar.size.y, 1.0), 0.0, 1.0)
	scroll_vertical = int(round(f * vb.max_value - vb.page * 0.5))
	bar.queue_redraw()
