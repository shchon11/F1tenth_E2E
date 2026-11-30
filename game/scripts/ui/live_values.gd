## 주행 HUD의 값 시계(12-01 책임자 "툭툭 끊기면서 바뀌는 게 짜쳐, 쭈르르륵 스무스하게"): 서버 상태(실시간 1배 40 Hz,
## 배속이면 60 Hz까지)를 받아 화면 주기마다 값을 이어 그린다. 숫자는 서버 값으로만 수렴하고 지어내지 않는다.
##
## 시계(now, 시뮬 시각): 가장 최근 상태의 시각 + 받은 뒤 지난 벽시계 × 배속 − 받는 간격 하나. 화면 주기마다 배속만큼 흐르고,
## 목표에서 벗어난 만큼은 천천히 당긴다(한 주기에 흐르는 양의 0.5~1.5배: 늘 앞으로만, 튀지 않음). 0.5 s 넘게 벗어나면
## (처음부터·새 세션·다시 보기에서 건너뜀) 그 자리로 바로. 배속은 최근 1 s 동안 받은 상태의 (시뮬 진행 / 벽시계).
## 일시정지·출발 전·끝이면 배속 0: 시계는 서버가 멈춘 시각으로 0.1 s 남짓에 미끄러져 가서 선다(그 시각의 값 그대로).
##
## 그 시각의 값:
## - 이어지는 값(속도·간격·조향·가감속·자리): 시계 양옆 상태 사이 직선 보간. 가장 최근 상태를 넘으면 그 값에 선다
##   (더 앞으로 지어내지 않음). 더하는 지연 = 받는 간격 하나.
## - 시간(이번 랩·남은 시간): 시뮬 시각과 같이 흐르므로 그 시각까지 그대로 셈(가장 최근 상태 뒤로는 간격 하나까지만).
##   랩이 그 사이에 끝났으면 새 랩의 0부터(옛 랩과 새 랩 사이를 섞지 않음).
## - 정해지는 값(최고 랩·직전 랩·바퀴·연속·접촉 수): 시계가 지난 가장 최근 상태의 값 그대로(보간 없음). 랩이 끝나는 순간
##   새 랩의 0과 같은 주기에 서버 값으로 바뀐다.
class_name LiveValues
extends RefCounted

const KEEP := 32                 # 버퍼에 두는 상태 수(서로 다른 시각)
const SNAP_S := 0.5              # 이만큼 벗어나면 바로 맞춤 [시뮬 s]
const PULL_TAU := 0.25           # 목표로 당기는 시간 상수 [s]
const STOP_TAU := 0.05           # 멈출 때 서버 시각으로 미끄러지는 시간 상수 [s]
const LAG_MAX := 0.25            # 받는 간격(= 더하는 지연)의 상한 [시뮬 s]

var frames: Array = []           # [{t, w, st}] 시각 순(같은 시각은 마지막 것으로 바꿈, w = 처음 받은 벽시계)
var now := -1.0                  # 화면 시계(시뮬 s); < 0 = 아직 없음
var rate := 0.0                  # 배속(시뮬 s / 벽시계 s)
var interval := 0.025            # 서로 다른 상태 사이 시뮬 간격의 가운데 값(= 더하는 지연)
var running := false
var fake_wall := -1.0            # 시험: >= 0이면 벽시계 대신
var _rx: Array = []              # [[벽시계, 시뮬 t]] 달리는 동안 최근 1 s
var _gaps: Array = []            # 서로 다른 상태 사이 시뮬 간격(최근 24개)
var _default_rate := 1.0


func wall() -> float:
	return fake_wall if fake_wall >= 0.0 else Time.get_ticks_usec() / 1e6


func reset() -> void:
	frames.clear()
	_rx.clear()
	now = -1.0
	rate = 0.0
	running = false


## 상태 한 장(시각 t, status). 시각이 뒤로 가거나 1 s 넘게 앞으로 뛰면 처음부터 다시 센다.
func push(st: Dictionary) -> void:
	var w := wall()
	var t := float(st.get("t", 0.0))
	if not frames.is_empty():
		var last := float(frames[-1].t)
		if t < last - 1e-6 or t > last + 1.0:
			reset()
	var was := running
	running = String(st.get("status", "")) == "running"
	var sp := float(st.get("speed", 0.0)) if st.get("speed") != null else 0.0
	_default_rate = sp if sp > 0.0 else 1.0
	if running and not was:
		_rx.clear()                  # 멈춰 있던 동안의 상태로 배속을 낮게 재지 않게
		rate = _default_rate
	if not frames.is_empty() and absf(t - float(frames[-1].t)) < 1e-6:
		frames[-1] = {"t": t, "w": float(frames[-1].w), "st": st}
	else:
		if not frames.is_empty() and running and was:
			_gaps.append(t - float(frames[-1].t))
			if _gaps.size() > 24:
				_gaps.pop_front()
			var g := _gaps.duplicate()
			g.sort()
			interval = clampf(float(g[g.size() / 2]), 0.005, LAG_MAX)
		frames.append({"t": t, "w": w, "st": st})
		if frames.size() > KEEP:
			frames.pop_front()
		if running:
			_rx.append([w, t])
			while _rx.size() > 2 and w - float(_rx[0][0]) > 1.0:
				_rx.pop_front()
	if now < 0.0:
		now = t


## 화면 한 주기(dt 벽시계 초): 시계를 흘리고 그 시각을 돌려준다
func advance(dt: float) -> float:
	if frames.is_empty():
		return now
	var newest: Dictionary = frames[-1]
	var t_new := float(newest.t)
	if not running:
		rate = 0.0
		if now < 0.0 or absf(t_new - now) > SNAP_S:
			now = t_new
		else:
			now += (t_new - now) * (1.0 - exp(-maxf(dt, 0.0) / STOP_TAU))
			if absf(t_new - now) < 5e-5:
				now = t_new
		return now
	var r := _default_rate
	if _rx.size() >= 2:
		var dw := float(_rx[-1][0]) - float(_rx[0][0])
		if dw > 0.15:
			r = clampf((float(_rx[-1][1]) - float(_rx[0][1])) / dw, 0.0, 8.0)
	rate = r if rate <= 0.0 else lerpf(rate, r, 1.0 - exp(-maxf(dt, 0.0) / 0.5))
	var goal := t_new + (wall() - float(newest.w)) * rate - interval
	goal = minf(goal, t_new + interval)
	if now < 0.0 or absf(goal - now) > SNAP_S:
		now = goal
		return now
	var adv := maxf(dt, 0.0) * rate
	var corr := (goal - (now + adv)) * (1.0 - exp(-maxf(dt, 0.0) / PULL_TAU))
	now += adv + clampf(corr, -0.5 * adv, 0.5 * adv)
	now = minf(now, t_new + interval)          # 가장 최근 상태 뒤로는 간격 하나까지만
	return now


## 시계가 지난 가장 최근 상태의 번호(없으면 0)
func _ia() -> int:
	for i in range(frames.size() - 1, -1, -1):
		if float(frames[i].t) <= now + 1e-9:
			return i
	return 0


## 정해지는 값의 상태(시계가 지난 가장 최근 상태)
func state() -> Dictionary:
	return frames[_ia()].st if not frames.is_empty() else {}


## 차 i의 정해지는 값(최고 랩·직전 랩·바퀴·연속·접촉 수): 시계가 지난 상태의 것. 다음 상태에서 랩이 끝났고 시계가 그
## 끝난 순간(다음 상태의 시각 − 그 상태의 랩 시간)을 지났으면 다음 상태의 것 -- 이번 랩이 0으로 돌아가는 같은 주기에 바뀐다
func car_state(i: int) -> Dictionary:
	if frames.is_empty():
		return {}
	var ia := _ia()
	var a := _car(frames[ia].st, i)
	if ia + 1 < frames.size() and float(frames[ia].t) <= now:
		var b := _car(frames[ia + 1].st, i)
		if b.get("lap_t") != null and int(b.get("lap", 0)) != int(a.get("lap", 0)) \
				and now >= float(frames[ia + 1].t) - float(b.lap_t) - 1e-9:
			return b
	return a


func _car(st: Dictionary, i: int) -> Dictionary:
	var cars: Array = st.get("cars", [])
	return cars[i] if i < cars.size() else {}


static func _speed_of(c: Dictionary) -> float:
	if c.get("speed") != null:
		return float(c.speed)
	return Vector2(float(c.get("v", 0.0)), float(c.get("vy", 0.0))).length()


## 이어지는 값(차 i의 key): 양옆 상태 사이 직선 보간, 가장 최근 상태를 넘으면 그 값. 없으면 null
func car_value(i: int, key: String) -> Variant:
	if frames.is_empty():
		return null
	var ia := _ia()
	var a := _car(frames[ia].st, i)
	var va: Variant = _speed_of(a) if key == "speed" and not a.is_empty() else a.get(key)
	if va == null:
		return null
	if ia + 1 >= frames.size() or float(frames[ia].t) > now:
		return float(va)
	var b := _car(frames[ia + 1].st, i)
	var vb: Variant = _speed_of(b) if key == "speed" and not b.is_empty() else b.get(key)
	if vb == null:
		return float(va)
	var ta := float(frames[ia].t)
	var f := clampf((now - ta) / maxf(float(frames[ia + 1].t) - ta, 1e-6), 0.0, 1.0)
	if key == "yaw":
		return lerp_angle(float(va), float(vb), f)
	return lerpf(float(va), float(vb), f)


## 본선 줄(st.race)의 이어지는 값(예: gap_m). 없으면 차 0의 같은 값
func race_value(key: String) -> Variant:
	if frames.is_empty():
		return null
	var ia := _ia()
	var ra: Dictionary = frames[ia].st.get("race", {})
	var va: Variant = ra.get(key) if not ra.is_empty() else _car(frames[ia].st, 0).get(key)
	if va == null:
		return null
	if ia + 1 >= frames.size() or float(frames[ia].t) > now:
		return float(va)
	var rb: Dictionary = frames[ia + 1].st.get("race", {})
	var vb: Variant = rb.get(key) if not rb.is_empty() else _car(frames[ia + 1].st, 0).get(key)
	if vb == null:
		return float(va)
	var ta := float(frames[ia].t)
	var f := clampf((now - ta) / maxf(float(frames[ia + 1].t) - ta, 1e-6), 0.0, 1.0)
	return lerpf(float(va), float(vb), f)


## 차 i의 이번 랩 시간(시계 시각). 그 시각이 다음 상태의 랩 안이면 그 랩에서 거꾸로, 아니면 지난 상태의 랩에서 앞으로 셈.
## 계시 전이면 null
func lap_time(i: int) -> Variant:
	if frames.is_empty():
		return null
	var ia := _ia()
	if ia + 1 < frames.size():
		var b := _car(frames[ia + 1].st, i)
		if b.get("lap_t") != null:
			var lb := float(b.lap_t) - (float(frames[ia + 1].t) - now)
			if lb >= 0.0:
				return lb
	var a := _car(frames[ia].st, i)
	if a.get("lap_t") == null:
		return null
	return maxf(0.0, float(a.lap_t) + (now - float(frames[ia].t)))


## 남은 시간(시계 시각, 0 아래로 가지 않음). 없으면 null
func time_left() -> Variant:
	if frames.is_empty():
		return null
	var ia := _ia()
	var tl: Variant = frames[ia].st.get("t_left")
	if tl == null:
		return null
	return maxf(0.0, float(tl) - (now - float(frames[ia].t)))
