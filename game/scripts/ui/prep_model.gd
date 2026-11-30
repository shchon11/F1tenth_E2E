## 준비 표시의 값(4차 SPEC §1, 서버 stages.py): 서버가 보내는 단계 메시지만으로 단계 줄과 준비 시계를 정한다. 화면 없이 시험한다.
## - 줄 = 단계의 대상(row). 지난번 단계 표(expect)가 있으면 그 차례로 처음부터, 없으면 단계가 올 때마다 붙는다.
##   줄(대상)이 없는 단계(앞 세션 정리·구성 확인·보내기)는 앞 줄이 이어진다.
## - 줄 상태: todo(아직) · cur(지금 단계의 줄, 띠) · done(지나감). 같은 줄이 뒤에 다시 오면 다시 cur(서버가 실제로 그 일을 함).
## - 시계 칸 = 단계. 칸 폭은 지난번에 잰 그 단계 시간에 비례(4차 SPEC은 똑같이 나눔: 실제로는 18단계 중 둘이 80~95 %라
##   똑같이 나누면 처음 1초에 줄이 거의 차고 남은 시간 동안 멈춘다). 지금 칸은 지난 시간 ÷ 지난번 시간, 0.95에서 멈춤.
##   지난번 기록이 없으면 칸도 채움도 없다(지어낸 진행률을 그리지 않는다).
## 다른 기다림(4차 SPEC §1.5: bag 가져오기 등)도 같은 모양: job_name = 그 일의 이름(기본 세션 준비).
class_name PrepModel
extends RefCounted

const FILL_CAP := 0.95
const MIN_CELL := 0.012          # 칸의 최소 폭(전체 대비): 0.00 s 단계도 칸 하나로 보이게

var job_name := "session"         # 받을 일(stage 메시지의 job)
var job_id := -1
var gen := -1
var rows: Array = []             # [{row, value, state}]
var expect: Array = []           # [{code, stage, row, dt}]
var expect_total := -1.0
var cur := {}                    # {code, stage, row, last_dt, t0}
var cur_row := ""
var n_started := 0               # 시작한 단계 수(칸 번호 = n_started - 1)
var phase := "wait"              # wait | ok | failed
var error := ""
var failed := {}                 # {code, stage, row, dt}
var values := {}                 # 줄 -> 값(서버가 알려 준 것)


## 일의 시작(code job, state start)이면 처음부터. 이 일의 메시지가 아니면 무시. 반환: 반영했나
func on_msg(m: Dictionary, now: float) -> bool:
	if String(m.get("job", "")) != job_name:
		return false
	var code := String(m.get("code", ""))
	var st := String(m.get("state", ""))
	if code == "job" and st == "start":
		_reset()
		job_id = int(m.get("id", -1))
		gen = int(m.get("gen", -1))
		expect = (m.get("expect", []) as Array).duplicate(true)
		expect_total = float(m.get("expect_total", -1.0)) if m.get("expect_total") != null else -1.0
		var v = m.get("values", {})
		if v is Dictionary:
			for k in v:
				values[String(k)] = String(v[k])
		for e in expect:
			_ensure_row(String((e as Dictionary).get("row", "")))
		return true
	if int(m.get("id", -2)) != job_id:
		return false
	var row := String(m.get("row", ""))
	if m.has("value") and row != "":
		values[row] = String(m.value)
		_ensure_row(row)
		for r in rows:
			if String(r.row) == row:
				r.value = String(m.value)
	if code == "job" and st == "end":
		if bool(m.get("ok", false)):
			phase = "ok"
			for r in rows:
				r.state = "done"
			cur = {}
		else:
			phase = "failed"
			error = String(m.get("error", ""))
			failed = (m.get("failed", {}) as Dictionary).duplicate() if m.get("failed") is Dictionary else {}
			var fr := String(failed.get("row", ""))
			if fr != "":
				_ensure_row(fr)
				_set_cur(fr)
		return true
	if st == "start":
		n_started += 1
		cur = {"code": code, "stage": String(m.get("stage", code)), "row": row,
			"last_dt": float(m.last_dt) if m.get("last_dt") != null else -1.0, "t0": now}
		if row != "":
			_ensure_row(row)
			_set_cur(row)
	elif st == "end" and not cur.is_empty() and String(cur.code) == code:
		cur["ended"] = true
	return true


## 서버가 응답하지 않음(연결 끊김) 등 일 밖의 실패: 지금 줄에서 멈춘다
func fail_outside(text: String, reason_code: String = "") -> void:
	if phase != "wait":
		return
	phase = "failed"
	error = text
	failed = {"code": reason_code if reason_code != "" else String(cur.get("code", "")), "stage": String(cur.get("stage", "")),
		"row": cur_row}


func _reset() -> void:
	rows = []
	expect = []
	expect_total = -1.0
	cur = {}
	cur_row = ""
	n_started = 0
	phase = "wait"
	error = ""
	failed = {}
	values = {}


func _ensure_row(row: String) -> void:
	if row == "":
		return
	for r in rows:
		if String(r.row) == row:
			return
	rows.append({"row": row, "value": String(values.get(row, "")), "state": "todo"})


func _set_cur(row: String) -> void:
	cur_row = row
	for r in rows:
		if String(r.row) == row:
			r.state = "cur"
		elif String(r.state) == "cur":
			r.state = "done"


## 실패 줄의 값(사유 낱말): 파일을 읽는 단계는 '불러오지 못함', 서버가 답하지 않으면 '서버 응답 없음', 나머지는 '만들지 못함'
func fail_word() -> String:
	var c := String(failed.get("code", ""))
	if c == "_noreply":
		return Copy.PREP_NO_REPLY
	if c in ["course", "car", "driver_file", "raceline", "sim_map", "import", "read", "_read"]:
		return Copy.PREP_LOAD_FAIL
	return Copy.PREP_MAKE_FAIL


## 실패 까닭에 들어 있는 파일 경로(있으면 '폴더/이름', 없으면 "")
func fail_file() -> String:
	var re := RegEx.new()
	re.compile("(/[^\\s'\":,]+\\.[A-Za-z0-9]{1,6})")
	var m := re.search(error)
	if m == null:
		return ""
	var p := m.get_string(1)
	return p.get_base_dir().get_file().path_join(p.get_file())


# ------------------------------------------------------------------ 시계
## 칸 폭(합 1): 지난번 단계 표가 있을 때만. 없으면 빈 배열
func cells() -> PackedFloat32Array:
	var out := PackedFloat32Array()
	if expect.is_empty():
		return out
	var tot := 0.0
	for e in expect:
		tot += maxf(float((e as Dictionary).get("dt", 0.0)), 0.0)
	var n := expect.size()
	var raw := PackedFloat32Array()
	for e in expect:
		var w := maxf(float((e as Dictionary).get("dt", 0.0)), 0.0) / tot if tot > 0.0 else 1.0 / n
		raw.append(maxf(w, MIN_CELL))
	var s := 0.0
	for w in raw:
		s += w
	for w in raw:
		out.append(w / s)
	return out


## 지금 칸 번호(0부터, 칸 수를 넘으면 마지막 칸). 아직 단계가 없으면 -1
func cell_index() -> int:
	var n := expect.size()
	if n_started <= 0 or n == 0:
		return -1
	return mini(n_started - 1, n - 1)


## 채운 비율(0..1): 끝난 칸 + 지금 칸 × min(지난 시간 ÷ 지난번 시간, 0.95). 기록이 없으면 -1(채움 없음)
func fill(now: float) -> float:
	var cs := cells()
	if cs.is_empty():
		return -1.0
	if phase == "ok":
		return 1.0
	var i := cell_index()
	if i < 0:
		return 0.0
	var f := 0.0
	for k in i:
		f += cs[k]
	var ld := float(cur.get("last_dt", -1.0))
	if ld > 0.0:
		f += cs[i] * minf((now - float(cur.get("t0", now))) / ld, FILL_CAP)
	elif ld == 0.0:
		f += cs[i] * FILL_CAP
	return clampf(f, 0.0, 1.0)


## 칸 경계(0..1, 처음·끝 빼고)
func ticks() -> PackedFloat32Array:
	var out := PackedFloat32Array()
	var cs := cells()
	var x := 0.0
	for k in maxi(cs.size() - 1, 0):
		x += cs[k]
		out.append(x)
	return out


## 지금 칸의 가운데(0..1). 칸이 없으면 0.5
func cell_center() -> float:
	var cs := cells()
	var i := cell_index()
	if cs.is_empty() or i < 0:
		return 0.5
	var x := 0.0
	for k in i:
		x += cs[k]
	return x + cs[i] * 0.5


## 기다림이 길어졌나(지난번 시간의 2배, 기록이 없으면 60 s)
func overdue(elapsed: float) -> bool:
	var lim := expect_total * 2.0 if expect_total > 0.0 else 60.0
	return elapsed >= lim


## 카메라가 내려오는 시간(지난번 준비 시간, 없으면 20 s)
func expected_s() -> float:
	return expect_total if expect_total > 0.0 else 20.0
