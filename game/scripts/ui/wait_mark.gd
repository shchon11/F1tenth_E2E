## 기다림 표시(4차 SPEC §1.1 문턱 · §1.5 그 밖의 기다림 · §9 진행률을 지어내지 않는다). 앱의 모든 기다림이 이 모양 하나를 쓴다:
## 낱말 하나(읽는 중 · 받는 중 · 연결 중 · 만드는 중 · 저장 중) + 아는 양이면 값(12 / 107 MB, 3 / 18)과 그만큼 찬 선,
## 모르면 선 위를 오가는 짧은 흰 토막. 선은 준비 시계의 선과 같다(바탕 t4, 흰 채움).
## 문턱: 0.3 s 안에 끝나면 아무것도 보이지 않는다. 0.3 s에 0.2 s 동안 나타나고, 나타난 뒤 적어도 0.6 s는 남는다.
## 실패(서버가 이 요청에 오류 한 줄 · 서버와 끊김 · 오래 답이 없음) = 그 자리에 까닭 한 줄 + '다시'. 다시 = 끊겼으면 다시 붙고
## 붙은 뒤에, 아니면 곧바로 retry_pressed(부르는 화면이 요청을 다시 보낸다).
## 자리는 부르는 화면이 정한다(자리 규칙 넷):
##   화면 자료(목록·자세히)   = 화면 제목 옆(beside: 제목 글 끝 + 28, 제목 줄 가운데) -- SPEC §1.5 '묶음 이름 옆에 읽는 중'과 같은 뜻
##   묶음·칸 자료              = 그 묶음 이름 옆 / 그 칸(그림) 자리
##   장면(3D)                  = 오른쪽 아래(오른쪽 맞춤)
##   버튼의 일(저장·만들기·받기) = 그 버튼 자리(attach: 버튼을 가리고 같은 자리, 주 버튼이면 SPEC §1.5 '받는 중인 주 버튼' 모양 =
##                               같은 크기 · 채움 없음 · t4 테 3px · 왼쪽 낱말 · 오른쪽 값 · 아래 6px 선)
## 이 부품은 초점을 가져가지 않는다(뒤로·그만은 화면이 그대로 받는다). 마우스를 올려도 아무것도 바뀌지 않는다.
class_name WaitMark
extends Control

signal retry_pressed

const SHOW_S := 0.3
const MIN_S := 0.6
const FADE_S := 0.2
const TIMEOUT_S := 30.0
const LINE_W := 96.0
const SEG := 0.32                   # 움직이는 토막: 선 폭 대비
const SWEEP_S := 1.1                # 토막이 한 번 지나가는 시간
const NOREPLY := Copy.SERVER_NO_REPLY
const LATE := Copy.NO_REPLY

var key := ""                       # 로그 이름(TENTH_WAIT)
var word := ""
var ops: Array = []                 # 이 기다림의 요청(op): 서버 오류가 이 op면 실패로
var phase := "idle"                 # idle | wait | hold(끝났지만 0.6 s를 채우는 중) | fail
var t0 := 0.0
var shown_at := -1.0
var hold_until := -1.0
var timeout_s := TIMEOUT_S
var reason := ""
var amount := []                    # [지금, 전체, 단위] (아는 양) 또는 []
var ratio := -1.0                   # 0..1(아는 양), -1 = 모름
var align := "left"                 # left | right | center (자리 기준)
var target: Button = null           # 버튼 자리
var anchor_label: Label = null      # 제목 옆 자리
var big := false                    # 주 버튼 모양
var _target_alpha := 1.0
var _retry_on_connect := false
var _built := false
var _row: HBoxContainer
var _word: Label
var _vals: Label
var _line: Control
var _fail: HBoxContainer
var _why: Label
var _again: Button
var _box: Panel
var _tw: Tween


static func make(p_key: String, pos: Vector2, p_align: String = "left") -> WaitMark:
	var w := WaitMark.new()
	w.key = p_key
	w.name = "Wait_" + p_key
	w.position = pos
	w.align = p_align
	w._build()
	return w


func _ready() -> void:
	_build()


func _build() -> void:
	if _built:
		return
	_built = true
	SimLink.request_error.connect(_on_request_error)
	SimLink.disconnected.connect(_on_disconnected)
	SimLink.connected.connect(_on_connected)
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	focus_mode = Control.FOCUS_NONE
	visible = false
	size = Vector2(LINE_W + 360, 40)
	_box = Panel.new()
	_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_box.visible = false
	add_child(_box)
	_row = HBoxContainer.new()
	_row.add_theme_constant_override("separation", 14)
	_row.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_row)
	_word = Kit.label("", &"HudName", Look.WHITE)
	_word.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	_row.add_child(_word)
	_vals = Kit.label("", &"HudName", Look.WHITE)
	_vals.add_theme_font_override("font", Look.font(600, true))
	_vals.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	_row.add_child(_vals)
	_line = Control.new()
	_line.custom_minimum_size = Vector2(LINE_W, 28)
	_line.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_line.draw.connect(_draw_line)
	_row.add_child(_line)
	_fail = HBoxContainer.new()
	_fail.add_theme_constant_override("separation", 28)
	_fail.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_fail.visible = false
	add_child(_fail)
	_why = Kit.label("", &"HudName", Look.WHITE)
	_why.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	_why.clip_text = true
	_why.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	_fail.add_child(_why)
	_again = Button.new()
	_again.name = "Again"
	_again.text = Copy.RETRY
	_again.theme_type_variation = &"Word"
	_again.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	_again.pressed.connect(retry)
	_fail.add_child(_again)


## 제목 옆 자리: 그 글이 끝나는 곳 + 28, 그 줄의 가운데(제목 글이 바뀌어도 따라감)
func beside(l: Label) -> WaitMark:
	_build()
	anchor_label = l
	return self


## 버튼 자리: 기다리는 동안 그 버튼을 가리고 같은 자리·크기에 그린다(주 버튼이면 '받는 중인 주 버튼' 모양)
func attach(b: Button) -> WaitMark:
	_build()
	if target != null and target != b and is_instance_valid(target) and visible:
		target.modulate.a = _target_alpha          # 다른 단추로 옮김: 앞 단추를 되돌림
	target = b
	big = String(b.theme_type_variation) == "Primary"
	_box.add_theme_stylebox_override("panel", Look.theme().get_stylebox(&"disabled", &"Primary"))
	# 주 버튼 = 낱말·값 34/700(값은 고정폭 숫자), 까닭 28/700. 낱말 단추 = 22/600(목록 자리와 같음)
	for l in [_word, _vals, _why]:
		(l as Label).theme_type_variation = &"Unit" if big else &"HudName"
		(l as Label).add_theme_color_override("font_color", Look.WHITE)
	_vals.add_theme_font_override("font", Look.font(700 if big else 600, true))
	_why.theme_type_variation = &"Value28" if big else &"HudName"
	return self


# ------------------------------------------------------------------ 시작·끝
## 기다림을 시작한다(이미 보이는 중이면 그대로 이어서: 깜빡이지 않게). p_ops = 서버 오류를 이 기다림의 실패로 볼 요청들
func begin(p_word: String, p_ops: Array = [], now: float = -1.0, p_timeout: float = TIMEOUT_S) -> void:
	_build()
	now = _now(now)
	word = p_word
	ops = p_ops.duplicate()
	timeout_s = p_timeout
	amount = []
	ratio = -1.0
	reason = ""
	if phase in ["wait", "hold", "fail"] and shown_at >= 0.0:
		phase = "wait"                    # 보이는 채로 다음 기다림(줄을 빨리 옮길 때 · 실패 뒤 다시)
		t0 = now
	else:
		phase = "wait"
		t0 = now
		shown_at = -1.0
	hold_until = -1.0
	if SimLink.status == "closed":
		fail(NOREPLY, now)
		return
	if visible and shown_at >= 0.0 and target != null and is_instance_valid(target):
		target.modulate.a = 0.0
	_sync(now)


## 아는 양: 지금 / 전체(단위). 전체를 모르면 total < 0(값만, 선은 움직임)
func progress(done: float, total: float, unit: String = "", now: float = -1.0) -> void:
	if phase != "wait":
		return
	amount = [done, total, unit]
	ratio = clampf(done / total, 0.0, 1.0) if total > 0.0 else -1.0
	_sync(_now(now))


## 단계 수: n번째(1부터) / 전체 단계, 그 단계 안의 비율(서버가 알려 준 것, 모르면 -1)
func steps(n: int, total: int, inner: float = -1.0, now: float = -1.0) -> void:
	if phase != "wait":
		return
	amount = [float(n), float(total), "step"]
	if total > 0:
		ratio = clampf((float(n - 1) + (clampf(inner, 0.0, 1.0) if inner >= 0.0 else 0.0)) / float(total), 0.0, 1.0)
	else:
		ratio = -1.0
	_sync(_now(now))


## 끝남: 아직 보이지 않았으면 바로 사라짐, 보였으면 나타난 뒤 0.6 s를 채우고. 반환 = 더 보일 시간(초, 0 = 곧바로 사라짐):
## 화면을 넘기는 기다림은 그만큼 뒤에 넘긴다
func done(now: float = -1.0) -> float:
	if phase == "idle":
		return 0.0
	now = _now(now)
	if phase == "wait":
		print("TENTH_WAIT %s end %.2f%s" % [key, now - t0, " shown" if shown_at >= 0.0 else ""])
	if phase == "hold":
		return maxf(hold_until - now, 0.0)
	if shown_at < 0.0 or phase == "fail":
		_hide()
		return 0.0
	phase = "hold"
	hold_until = maxf(now, shown_at + MIN_S)
	_sync(now)
	return hold_until - now


## 서버 일의 단계 메시지(stages.py, 일 시작·단계 시작·끝) -> 'n / 전체'와 선. 전체 = 지난번 같은 일의 단계 수(expect),
## 모르면 값 없이 움직이는 선(지어내지 않음). 일이 실패로 끝나면 까닭 + 다시
var _job := {}
var use_ratio := true               # 단계 안의 비율을 선에 쓸까(코스 자동 생성의 '시도 수 / 최대'는 끝까지의 몫이 아니라 끔)


func job_stage(st: Dictionary, now: float = -1.0) -> void:
	var jid := int(st.get("id", -1))
	var code := String(st.get("code", ""))
	var state := String(st.get("state", ""))
	if code == "job" and state == "start":
		_job = {"id": jid, "n": 0, "total": (st.get("expect", []) as Array).size()}
		return
	if _job.is_empty() or int(_job.id) != jid:
		return
	if code == "job":
		if state == "end" and not bool(st.get("ok", true)) and phase == "wait":
			fail(String(st.get("error", "")), now)
		if state == "end":
			_job = {}
		return
	if state == "start":
		_job.n = int(_job.n) + 1
	if int(_job.total) > 0:
		steps(mini(int(_job.n), int(_job.total)), int(_job.total),
			float(st.ratio) if (use_ratio and st.get("ratio") != null) else -1.0, now)


## 화면에 장면이 없을 때 등: 보이지 않게만(기다림은 그대로 센다)
var muted := false


func set_muted(on: bool) -> void:
	muted = on
	if on:
		visible = false
	elif shown_at >= 0.0 and phase != "idle":
		visible = true


## 실패: 그 자리에 까닭 한 줄 + '다시'(곧바로 보임)
func fail(text: String, now: float = -1.0) -> void:
	_build()
	now = _now(now)
	reason = text.replace("\n", " ").strip_edges()
	if reason == "":
		reason = LATE
	print("TENTH_WAIT %s fail %.2f %s" % [key, now - t0, reason])
	var had_focus := target != null and is_instance_valid(target) and target.has_focus()
	phase = "fail"
	if shown_at < 0.0:
		shown_at = now
		_appear()
	_sync(now)
	if had_focus and _again.is_visible_in_tree():
		_again.grab_focus()


## 화면을 떠남 등: 바로 지운다(문턱·최소 시간 없이)
func clear() -> void:
	if phase == "wait":
		print("TENTH_WAIT %s cancel %.2f" % [key, _now(-1.0) - t0])
	_hide()


func retry() -> void:
	if phase != "fail":
		return
	var now := _now(-1.0)
	if SimLink.status in ["closed", "connecting"]:
		_retry_on_connect = true
		if SimLink.status == "closed":
			SimLink.reopen()
		phase = "wait"
		reason = ""
		word = word if word != "" else Copy.CONNECTING
		t0 = now
		timeout_s = maxf(timeout_s, 10.0)
		_sync(now)
		return
	phase = "wait"
	t0 = now
	reason = ""
	_sync(now)
	retry_pressed.emit()


func is_waiting() -> bool:
	return phase == "wait"


func is_shown() -> bool:
	return visible and shown_at >= 0.0


func failed() -> bool:
	return phase == "fail"


## 지금 보이는 낱말(서버에 붙는 중이면 '연결 중')
func shown_word() -> String:
	if phase == "fail":
		return reason
	return Copy.CONNECTING if SimLink.status == "connecting" else word


func values_text() -> String:
	if amount.is_empty():
		return ""
	var unit := String(amount[2])
	if unit == "MB":
		return ("%.1f / %.1f MB" % [float(amount[0]), float(amount[1])]) if float(amount[1]) > 0.0 else "%.1f MB" % float(amount[0])
	if unit == "step":
		return "%d / %d" % [int(amount[0]), int(amount[1])] if int(amount[1]) > 0 else ""
	var a := ("%d" % int(amount[0])) if is_equal_approx(float(amount[0]), roundf(float(amount[0]))) else "%.1f" % float(amount[0])
	var b := ("%d" % int(amount[1])) if is_equal_approx(float(amount[1]), roundf(float(amount[1]))) else "%.1f" % float(amount[1])
	return (a + " / " + b if float(amount[1]) > 0.0 else a) + ((" " + unit) if unit != "" else "")


# ------------------------------------------------------------------ 시간
func tick(now: float = -1.0) -> void:
	now = _now(now)
	match phase:
		"wait":
			if shown_at < 0.0 and now - t0 >= SHOW_S:
				shown_at = now
				print("TENTH_WAIT %s show %s" % [key, shown_word()])
				_appear()
			if timeout_s > 0.0 and now - t0 >= timeout_s and not _retry_on_connect:
				fail(LATE, now)
				return
			if _retry_on_connect and timeout_s > 0.0 and now - t0 >= timeout_s:
				_retry_on_connect = false
				fail(NOREPLY, now)
				return
		"hold":
			if now >= hold_until:
				_hide()
				return
	if visible:
		_sync(now)


func _process(_dt: float) -> void:
	if phase != "idle":
		tick(-1.0)


func _now(now: float) -> float:
	return now if now >= 0.0 else App.elapsed_s()


func _appear() -> void:
	visible = not muted
	modulate.a = 0.0
	if is_inside_tree():
		if _tw != null:
			_tw.kill()
		_tw = create_tween()
		_tw.tween_property(self, "modulate:a", 1.0, FADE_S)
	else:
		modulate.a = 1.0
	if target != null and is_instance_valid(target):
		_target_alpha = target.modulate.a if target.modulate.a > 0.0 else _target_alpha
		target.modulate.a = 0.0
	mouse_filter = Control.MOUSE_FILTER_STOP if target != null else Control.MOUSE_FILTER_IGNORE


func _hide() -> void:
	phase = "idle"
	shown_at = -1.0
	hold_until = -1.0
	_retry_on_connect = false
	visible = false
	modulate.a = 1.0
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	if target != null and is_instance_valid(target):
		target.modulate.a = _target_alpha


# ------------------------------------------------------------------ 그리기
func _sync(_now_s: float) -> void:
	var fail_on := phase == "fail"
	_row.visible = not fail_on
	_fail.visible = fail_on
	_word.text = shown_word() if not fail_on else ""
	_vals.text = values_text()
	_vals.visible = _vals.text != ""
	_why.text = reason
	if target != null and is_instance_valid(target) and visible:
		_place_on_target()
	else:
		_place_inline()
	_line.queue_redraw()


func _place_inline() -> void:
	_box.visible = false
	if anchor_label != null and is_instance_valid(anchor_label):
		var f := anchor_label.get_theme_font(&"font")
		var fs := anchor_label.get_theme_font_size(&"font_size")
		var tw := f.get_string_size(anchor_label.text, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x if f != null else 200.0
		var p := get_parent() as Control
		var origin := p.get_global_rect().position if p != null else Vector2.ZERO
		var lr := anchor_label.get_global_rect()
		position = lr.position - origin + Vector2(tw + 28.0, maxf(lr.size.y, float(fs) * 1.3) * 0.5 - 14.0)
	_line.custom_minimum_size = Vector2(LINE_W, 28)
	_row.size = Vector2.ZERO
	_fail.size = Vector2.ZERO
	_why.custom_minimum_size.x = 0.0
	var w := _row.get_combined_minimum_size().x if _row.visible else _fail.get_combined_minimum_size().x
	if _fail.visible:
		var fw := _why.get_theme_font(&"font")
		var tw := fw.get_string_size(_why.text, HORIZONTAL_ALIGNMENT_LEFT, -1, _why.get_theme_font_size(&"font_size")).x if fw != null else 300.0
		_why.custom_minimum_size.x = minf(tw, 620.0)
		w = _fail.get_combined_minimum_size().x
	var x := 0.0
	if align == "right":
		x = -w
	elif align == "center":
		x = -w * 0.5
	_row.position = Vector2(x, 0)
	_fail.position = Vector2(x, 0)


## 버튼 자리: 그 버튼의 화면 자리·크기 그대로
func _place_on_target() -> void:
	var p := get_parent() as Control
	var r := target.get_global_rect()
	var origin := p.get_global_rect().position if p != null else Vector2.ZERO
	position = r.position - origin
	size = r.size
	_box.visible = big
	_box.position = Vector2.ZERO
	_box.size = r.size
	var pad := 36.0 if big else 0.0
	_line.custom_minimum_size = Vector2(0, 28) if big else Vector2(LINE_W, 28)
	_row.position = Vector2(pad, (r.size.y - 40.0) * 0.5 if not big else (r.size.y - 52.0) * 0.5)
	_row.size = Vector2(r.size.x - pad * 2.0, 0) if big else Vector2.ZERO
	_fail.position = _row.position
	_fail.size = Vector2(maxf(r.size.x - pad * 2.0, 0.0), 0) if big else Vector2.ZERO
	if big:
		_word.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		_why.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		_why.custom_minimum_size.x = 0.0
	else:
		var fw := _why.get_theme_font(&"font")
		var tw := fw.get_string_size(_why.text, HORIZONTAL_ALIGNMENT_LEFT, -1, _why.get_theme_font_size(&"font_size")).x if fw != null else 300.0
		_why.custom_minimum_size.x = minf(tw, 520.0)
	queue_redraw()


func _draw() -> void:
	# 주 버튼 모양: 아래 변에 6px 선(받은 만큼 / 모르면 움직이는 토막)
	if not big or target == null or phase == "fail" or not visible:
		return
	var w := size.x
	var y := size.y - 3.0 - 3.0
	_bar(self, Rect2(Vector2(3.0, y), Vector2(w - 6.0, 6.0)), false)


func _draw_line() -> void:
	if big:
		return
	var w := _line.size.x
	_bar(_line, Rect2(Vector2(0, 12), Vector2(w, 4)), true)


## 선 하나: 바탕(t4) + 흰 채움(아는 양) 또는 오가는 흰 토막(모름)
func _bar(c: CanvasItem, r: Rect2, base: bool) -> void:
	if base:
		c.draw_rect(r, Color(Look.WHITE, 0.30))
	if ratio >= 0.0:
		if ratio > 0.0:
			c.draw_rect(Rect2(r.position, Vector2(r.size.x * ratio, r.size.y)), Look.WHITE)
		return
	var t := fmod(App.elapsed_s(), SWEEP_S) / SWEEP_S
	var seg := r.size.x * SEG
	var x0 := -seg + (r.size.x + seg) * t
	var a := maxf(x0, 0.0)
	var b := minf(x0 + seg, r.size.x)
	if b > a:
		c.draw_rect(Rect2(r.position + Vector2(a, 0), Vector2(b - a, r.size.y)), Look.WHITE)


# ------------------------------------------------------------------ 서버
func _on_request_error(op: String, text: String) -> void:
	if phase != "wait" or op == "" or not (op in ops):
		return
	fail(text)


func _on_disconnected(_reason: String) -> void:
	if phase == "wait":
		_retry_on_connect = false
		fail(NOREPLY)


func _on_connected(_info: Dictionary) -> void:
	if _retry_on_connect and phase == "wait":
		_retry_on_connect = false
		t0 = _now(-1.0)
		retry_pressed.emit()
