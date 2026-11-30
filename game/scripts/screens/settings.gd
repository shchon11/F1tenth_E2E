## 설정(12-01 책임자 "메인의 설정이 안 쓰이고 있는데, 다른 게임들처럼 그래픽 품질을 설정할 수 있게"): 값 줄만, 설명 없음.
## 왼쪽 = 그래픽: 품질(자동 · 낮음 · 중간 · 높음, 자동이면 고른 단계를 값 옆에) + 묶인 항목(따로 바꾸면 '사용자 지정').
## 오른쪽 = 일반: 출발 3·2·1, 자동 업데이트(실행기가 시작할 때 읽음 -> 바꾸면 '다음 실행부터'), 프레임 상한, 수직 동기, 화면.
## 바로 적용·저장(~/.config/tenth/settings.json, Gfx). 마우스 규칙은 다른 화면과 같다(ValueRow: 누른 줄만 값이 바뀜).
extends Control

signal back_pressed

const GENERAL := [["countdown", Copy.SET_COUNTDOWN], ["auto_update", Copy.SET_AUTO_UPDATE],
	["fps_cap", Copy.SET_FPS_CAP], ["vsync", Copy.SET_VSYNC],
	["window", Copy.SET_WINDOW]]

var _rows := {}
var _built := false
var _words: MarginContainer
var _auto_update_at_start := true


func _ready() -> void:
	_build()


func _build() -> void:
	if _built:
		return
	_built = true
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	Kit.veil(self, 0.62)
	Kit.title(self, Copy.SET_TITLE)
	var left := Kit.column(self, Kit.CONTENT_Y - 40, 6)
	left.add_child(Kit.label(Copy.SET_GFX, &"Label22"))
	_add(left, "quality", Copy.SET_QUALITY)
	for it in Gfx.ITEMS:
		_add(left, String(it[0]), String(it[1]))
	left.add_child(Kit.gap(40))
	_words = Kit.words([Copy.BACK])
	left.add_child(_words)
	Kit.word_button(_words, Copy.BACK).pressed.connect(func(): back_pressed.emit())
	var right := Kit.column(self, Kit.CONTENT_Y - 40, 6)
	right.position.x = Kit.COL_X + Kit.COL_W + 84
	right.add_child(Kit.label(Copy.SET_GENERAL, &"Label22"))
	for kv in GENERAL:
		_add(right, String(kv[0]), String(kv[1]))
	_auto_update_at_start = Gfx.auto_update_on()


func _add(col: VBoxContainer, key: String, name: String) -> void:
	var r := Kit.value_row(key, name)
	r.stepped.connect(_on_step)
	col.add_child(r)
	_rows[key] = r


func open() -> void:
	_build()
	_refresh()


func focus_default() -> void:
	(_rows["quality"] as Control).grab_focus()


func primary_button() -> Button:
	return _rows["quality"]


func _refresh() -> void:
	(_rows["quality"] as ValueRow).set_value(Gfx.quality_text())
	for it in Gfx.ITEMS:
		(_rows[it[0]] as ValueRow).set_value(Gfx.item_text(String(it[0])))
	(_rows["countdown"] as ValueRow).set_value(Copy.ON if bool(Gfx.get_value("countdown")) else Copy.OFF)
	var au := Gfx.auto_update_on()
	(_rows["auto_update"] as ValueRow).set_value((Copy.ON if au else Copy.OFF) + ("" if au == _auto_update_at_start else Copy.SET_NEXT_RUN))
	var cap := int(Gfx.get_value("fps_cap"))
	(_rows["fps_cap"] as ValueRow).set_value(Copy.SET_NO_CAP if cap <= 0 else "%d" % cap)
	(_rows["vsync"] as ValueRow).set_value(Copy.ON if bool(Gfx.get_value("vsync")) else Copy.OFF)
	(_rows["window"] as ValueRow).set_value(Copy.SET_FULLSCREEN if String(Gfx.get_value("window")) == "fullscreen" else Copy.SET_WINDOWED)


func _on_step(key: String, d: int) -> void:
	match key:
		"quality":
			Gfx.step_quality(d)
		"countdown", "vsync":
			Gfx.set_value(key, not bool(Gfx.get_value(key)))
			Gfx.apply()
		"auto_update":
			Gfx.set_value("auto_update", not Gfx.auto_update_on())
		"fps_cap":
			var i := Gfx.FPS_CAPS.find(int(Gfx.get_value("fps_cap")))
			Gfx.set_value("fps_cap", Gfx.FPS_CAPS[clampi((i if i >= 0 else 3) + d, 0, Gfx.FPS_CAPS.size() - 1)])
			Gfx.apply()
		"window":
			Gfx.set_value("window", "window" if String(Gfx.get_value("window")) == "fullscreen" else "fullscreen")
			Gfx.apply()
		_:
			Gfx.step_item(key, d)
	_refresh()


func _unhandled_input(ev: InputEvent) -> void:
	if not visible:
		return
	if ev.is_action_pressed("ui_cancel"):
		back_pressed.emit()
		get_viewport().set_input_as_handled()
