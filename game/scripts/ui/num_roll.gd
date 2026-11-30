## 숫자가 바뀔 때 툭 바뀌지 않고 0.25 s에 새 값으로 굴러간다(12-01: 훈련 화면의 업데이트 수·남은 시간·점수).
## 처음 보이는 값과 숫자가 아닌 값(—)은 바로. 굴러가는 동안 글 = fmt(지금 값), 끝에서 fmt(새 값) 그대로(서버 값 정확히).
## 굴러가는 중에 또 바뀌면 지금 보이는 값에서 이어 굴러간다. 값 자체를 바꾸지 않고 보이는 글만 굴린다.
## 헤드리스(시험)에서는 시간이 흐르지 않으므로 바로 새 값(force = 굴림을 시험할 때 켬, Tween.custom_step으로 흘림).
class_name NumRoll
extends RefCounted

const ROLL_S := 0.25
static var force := false


## label에 값 v를 보인다. fmt: 숫자 -> 글. v가 null이면 none_text를 바로. from: 새로 만든 글(목록을 다시 지음)이 앞 값을
## 모를 때 그 자리의 앞 값(있으면 거기서 굴러감)
static func show(label: Label, v: Variant, fmt: Callable, none_text: String = "—", from: Variant = null) -> void:
	var tw: Tween = label.get_meta("roll_tw") if label.has_meta("roll_tw") else null
	if v == null or not (v is float or v is int):
		if tw != null and tw.is_valid():
			tw.kill()
		label.remove_meta("roll_to")
		label.remove_meta("roll_at")
		label.text = none_text if v == null else str(v)
		return
	var to := float(v)
	if not label.has_meta("roll_to") and (from is float or from is int):
		label.set_meta("roll_to", float(from))
		label.set_meta("roll_at", float(from))
	var had := label.has_meta("roll_to")
	var prev := float(label.get_meta("roll_to")) if had else to
	label.set_meta("roll_to", to)
	if had and is_equal_approx(prev, to):
		if tw == null or not tw.is_valid() or not tw.is_running():
			label.text = fmt.call(to)          # 글 모양(예: 목표 수)이 바뀌었을 수 있음
		return
	var rolling := force or DisplayServer.get_name() != "headless"
	if not had or not rolling:
		if tw != null and tw.is_valid():
			tw.kill()
		label.set_meta("roll_at", to)
		label.text = fmt.call(to)
		return
	var start := float(label.get_meta("roll_at", prev))
	if tw != null and tw.is_valid():
		tw.kill()
	label.text = fmt.call(start)
	# 장면 트리의 tween을 글에 묶음: 새로 지은 줄(아직 화면 밖)은 화면에 붙는 순간 굴러가고, 글이 사라지면 같이 끝남
	tw = (Engine.get_main_loop() as SceneTree).create_tween()
	if not force:
		tw.bind_node(label)
	tw.tween_method(func(x: float):
		label.set_meta("roll_at", x)
		label.text = fmt.call(x), start, to, ROLL_S).set_trans(Tween.TRANS_CUBIC).set_ease(Tween.EASE_OUT)
	tw.tween_callback(func():
		label.set_meta("roll_at", to)
		label.text = fmt.call(to))
	label.set_meta("roll_tw", tw)
