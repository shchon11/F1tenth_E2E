## 보낸 쪽 시각(t, 초: 학습 PC가 묶음을 쓴 벽시계 wt)으로 묶음을 고르게 재생하는 시계(지터 버퍼). 12-01 관전 "왜 이렇게 버벅여":
## 받은 때(전송 흔들림·몰려 옴)가 아니라 묶음 시각 사이를 화면 주기마다 이어 그린다.
## - 재생 시각 = 지금 벽시계 − (받은 때 − 묶음 시각의 최근 최솟값) − 지연. 지연 = 묶음 간격의 가운데 값 + 최근 24개 중 가장 늦게 온 정도
##   + 화면 한 주기: 다음 묶음이 대개 그 시각 전에 와 있다(보간할 양쪽이 있음).
## - 시계는 벽시계와 같이 흐르고(1배), 목표에서 벗어난 만큼은 ±10 % 빠르기 안에서 천천히 맞춘다(움직임 빠르기가 출렁이지 않음).
##   1.5 s 넘게 벗어나면 바로 맞춤.
## - 가장 최근 묶음 뒤로는 간격의 40 %(0.15 s까지)만 앞으로 간다(늦은 묶음: 짧게 외삽, 오면 이어서). 그 뒤로는 선다.
## - 묶음이 끊긴 사이가 길면(PPO 갱신: 수 초~30 s) 다음 묶음은 새 구간: 지난 것을 버리고 그 묶음에서 다시 시작(break 돌려줌).
## 한 화면 주기에 한 번만 흐른다(sample: 먼저 부른 쪽이 흘리고 나머지는 같은 값).
class_name PlayClock
extends RefCounted

const KEEP := 24
const PULL_TAU := 1.0
const SNAP_S := 1.5

var now := -1.0                  # 재생 시각(보낸 쪽 시계); < 0 = 아직 없음
var newest := -1.0               # 가장 최근 묶음 시각
var interval := 0.35             # 묶음 사이 간격(가운데 값)
var delay := 0.5                 # 지터 버퍼
var rx_newest := -1.0            # 가장 최근 묶음을 받은 벽시계
var fake_wall := -1.0            # 시험: >= 0이면 벽시계 대신
var _arr: Array = []             # [[받은 벽시계, 묶음 시각]]
var _gaps: Array = []
var _frame := -1
var _wall := -1.0


func wall() -> float:
	return fake_wall if fake_wall >= 0.0 else Time.get_ticks_usec() / 1e6


func reset() -> void:
	now = -1.0
	newest = -1.0
	rx_newest = -1.0
	_arr.clear()
	_frame = -1
	_wall = -1.0


## 묶음 하나(보낸 쪽 시각 t). 끊긴 사이가 길었거나 시각이 뒤로 갔으면 true(새 구간: 그리는 쪽은 지난 묶음을 버림)
func push(t: float) -> bool:
	var w := wall()
	var brk := newest >= 0.0 and (t < newest - 1e-6 or t - newest > maxf(2.0, 6.0 * interval))
	if brk:
		_arr.clear()
		now = -1.0
	elif newest >= 0.0 and t > newest + 1e-6:
		_gaps.append(t - newest)
		if _gaps.size() > KEEP:
			_gaps.pop_front()
		var g := _gaps.duplicate()
		g.sort()
		interval = clampf(float(g[g.size() / 2]), 0.016, 2.0)
	if t > newest or brk:
		newest = t
		rx_newest = w
	_arr.append([w, t])
	if _arr.size() > KEEP:
		_arr.pop_front()
	var offs: Array = _arr.map(func(a): return float(a[0]) - float(a[1]))
	var base: float = offs.min()
	var late: Array = offs.map(func(o): return float(o) - base)
	delay = clampf(interval + float(late.max()) + 1.0 / 60.0, 0.05, 3.0)
	return brk


func _base() -> float:
	var b := INF
	for a in _arr:
		b = minf(b, float(a[0]) - float(a[1]))
	return b


## 이번 화면 주기의 재생 시각(주기마다 한 번 흐름)
func sample() -> float:
	var f := Engine.get_process_frames()
	if f == _frame:
		return now
	_frame = f
	var w := wall()
	var dt := w - _wall if _wall >= 0.0 else 0.0
	_wall = w
	return advance(dt)


func advance(dt: float) -> float:
	if _arr.is_empty():
		return now
	var goal := wall() - _base() - delay
	var cap := newest + minf(0.4 * interval, 0.15)
	if now < 0.0 or absf(goal - now) > SNAP_S:
		now = minf(goal, cap)
		return now
	dt = clampf(dt, 0.0, 0.25)
	var corr := (goal - (now + dt)) * (1.0 - exp(-dt / PULL_TAU))
	now += dt + clampf(corr, -0.1 * dt, 0.1 * dt)
	now = minf(now, cap)
	return now


## 묶음이 끊긴 지(초). 받은 적이 없으면 0
func starved_for() -> float:
	return wall() - rx_newest if rx_newest >= 0.0 else 0.0
