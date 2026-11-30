## 주행 준비 화면의 장애물 배치 상태(12-01): 오른쪽 코스 미리 보기 위에서 장애물을 놓고·옮기고·돌리고·지운다.
## 조작(마우스 원칙: 올리기만으로는 아무것도 바뀌지 않음)
##   배치 상태 밖: 미리 보기를 누르면 begin_asked(주행 준비가 배치 상태로 들어감). 막힌 장애물은 늘 붉은 테 + 까닭 낱말.
##   배치 상태: 빈 곳 누름 = 장애물 추가(고른 크기) / 장애물 누름 = 고르기, 끌기 = 옮기기 / 고른 장애물에서 휠·Q·E = 돌리기 /
##             Delete·오른쪽 누름 = 지우기 / [ ] = 크기 단계 / Esc = 나옴(주행 준비·main이 받음)
## 계산·그리기는 코스 편집기와 같은 BoxPlace. 상자를 바꾸면 changed(상자 목록) -> 주행 준비가 서버 검사(layout_check)를 묻고
## 그 답을 set_check로 넣는다.
class_name BoxPlacer
extends Control

signal begin_asked
signal changed(boxes: Array)
signal selected(i: int)

var active := false
var boxes: Array = []
var sel := -1
var check: Dictionary = {}
var centerline: Variant = null
var presets: Array = []
var max_boxes := 18
var last_size: Dictionary = BoxPlace.DEFAULT_SIZE.duplicate()
var _map: Control
var _overlay: Control
var _drag := -1
var _drag_off := Vector2.ZERO
var _moved := false


func _ready() -> void:
	_build()


func _build() -> void:
	if _map != null:
		return
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	_map = Control.new()
	_map.name = "Map"
	_map.set_anchors_preset(Control.PRESET_FULL_RECT)
	_map.mouse_filter = Control.MOUSE_FILTER_STOP
	_map.focus_mode = Control.FOCUS_NONE
	_map.gui_input.connect(_map_input)
	add_child(_map)
	_overlay = Control.new()
	_overlay.name = "Overlay"
	_overlay.set_anchors_preset(Control.PRESET_FULL_RECT)
	_overlay.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_overlay.draw.connect(_draw)
	add_child(_overlay)


## 배치 상태로: 지금 상자(미리 보기의 배치)를 받아 고친다
func begin(p_boxes: Array, p_cl: Variant, p_presets: Array, p_max: int) -> void:
	_build()
	boxes = []
	for b in p_boxes:
		var c: Dictionary = (b as Dictionary).duplicate()
		c.erase("i")
		boxes.append(c)
	centerline = p_cl
	presets = p_presets
	max_boxes = maxi(1, p_max)
	if not boxes.is_empty():
		var b0: Dictionary = boxes[0]
		last_size = {"w": float(b0.w), "d": float(b0.d), "h": float(b0.h)}
	elif not presets.is_empty():
		last_size = {"w": float(presets[0].w), "d": float(presets[0].d), "h": float(presets[0].h)}
	sel = -1
	_drag = -1
	active = true
	_overlay.queue_redraw()


func end() -> void:
	active = false
	sel = -1
	_drag = -1
	_overlay.queue_redraw()


## 배치 상태 밖: 미리 보기의 상자와 그 검사(막힌 장애물 표시만)
func show_boxes(p_boxes: Array, p_check: Dictionary) -> void:
	if active:
		return
	boxes = p_boxes.duplicate(true)
	check = p_check
	if _overlay != null:
		_overlay.queue_redraw()


func set_check(c: Dictionary) -> void:
	check = c
	if _overlay != null:
		_overlay.queue_redraw()


func selected_box() -> Dictionary:
	return boxes[sel] if sel >= 0 and sel < boxes.size() else {}


# ------------------------------------------------------------------ 고치기
func add_at(p: Vector2) -> int:
	if boxes.size() >= max_boxes:
		return -1
	boxes.append(BoxPlace.new_box(p, centerline, last_size))
	_select(boxes.size() - 1)
	_changed()
	return sel


func move_selected(p: Vector2) -> void:
	if sel >= 0 and sel < boxes.size():
		boxes[sel].x = p.x
		boxes[sel].y = p.y
		_changed()


func rotate_selected(d: float) -> void:
	if sel >= 0 and sel < boxes.size():
		boxes[sel].yaw = wrapf(float(boxes[sel].yaw) + d, -PI, PI)
		_changed()


func delete_at(i: int) -> void:
	if i >= 0 and i < boxes.size():
		boxes.remove_at(i)
		# 검사 답의 번호가 밀리므로 다음 답이 올 때까지 표시를 비운다
		check = {}
		_select(-1)
		_changed()


func step_size(d: int) -> void:
	if sel < 0 or sel >= boxes.size() or presets.is_empty():
		return
	BoxPlace.step_size(boxes[sel], presets, d)
	last_size = {"w": float(boxes[sel].w), "d": float(boxes[sel].d), "h": float(boxes[sel].h)}
	_changed()


func _select(i: int) -> void:
	sel = i
	if i >= 0 and i < boxes.size():
		last_size = {"w": float(boxes[i].w), "d": float(boxes[i].d), "h": float(boxes[i].h)}
	selected.emit(i)
	_overlay.queue_redraw()


func _changed() -> void:
	changed.emit(boxes)
	_overlay.queue_redraw()


# ------------------------------------------------------------------ 입력
func _map_input(ev: InputEvent) -> void:
	if ev is InputEventMouseButton:
		var mb := ev as InputEventMouseButton
		if not active:
			if mb.button_index == MOUSE_BUTTON_LEFT and mb.pressed:
				begin_asked.emit()
				_map.accept_event()
			return                                   # 휠 등은 지나감(배치 상태 밖에서는 아무 일 없음)
		var p := BoxPlace.to_sim(_map, mb.position)
		if mb.button_index == MOUSE_BUTTON_LEFT:
			if mb.pressed:
				var i := BoxPlace.box_at(boxes, p)
				if i >= 0:
					_select(i)
					_drag = i
					_drag_off = Vector2(float(boxes[i].x), float(boxes[i].y)) - p
				else:
					_drag = add_at(p)
					_drag_off = Vector2.ZERO
			else:
				_drag = -1
		elif mb.button_index == MOUSE_BUTTON_RIGHT and mb.pressed:
			delete_at(BoxPlace.box_at(boxes, p))
		elif mb.pressed and mb.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN] and sel >= 0:
			rotate_selected(BoxPlace.STEP_ROT * (1.0 if mb.button_index == MOUSE_BUTTON_WHEEL_UP else -1.0))
		_map.accept_event()
	elif ev is InputEventMouseMotion and active and _drag >= 0 and _drag < boxes.size():
		var mm := ev as InputEventMouseMotion
		if (mm.button_mask & MOUSE_BUTTON_MASK_LEFT) == 0:
			_drag = -1
			return
		move_selected(BoxPlace.to_sim(_map, mm.position) + _drag_off)
		_map.accept_event()


func _unhandled_input(ev: InputEvent) -> void:
	if not active or not is_visible_in_tree() or not (ev is InputEventKey) or not (ev as InputEventKey).pressed:
		return
	var k := (ev as InputEventKey).keycode
	if k in [KEY_DELETE, KEY_BACKSPACE] and sel >= 0:
		delete_at(sel)
	elif k == KEY_BRACKETLEFT:
		step_size(-1)
	elif k == KEY_BRACKETRIGHT:
		step_size(1)
	elif k == KEY_Q:
		rotate_selected(BoxPlace.STEP_ROT)
	elif k == KEY_E:
		rotate_selected(-BoxPlace.STEP_ROT)
	else:
		return
	get_viewport().set_input_as_handled()


func _process(_dt: float) -> void:
	# 카메라가 옮겨 가는 동안(위에서 보기로 0.4 s)에도 테가 상자를 따라가게
	if is_visible_in_tree() and (active or not check.get("problems", []).is_empty()):
		_overlay.queue_redraw()


func _draw() -> void:
	if boxes.is_empty() or not is_visible_in_tree():
		return
	BoxPlace.draw(_overlay, boxes, sel if active else -1, BoxPlace.problems(check))
