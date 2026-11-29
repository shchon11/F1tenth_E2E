extends TestCase
## 준비 단계 알림(11-30, 서버 stages.py): SimLink가 새 stage 메시지(job·id·code·stage·row·value·state·t·ratio·last_dt ...)를
## 오류 없이 받아 그대로 넘기고(stage_received), 일 종류마다 마지막 메시지를 들고 있는지. 화면(준비 표시)은 test_prep.gd.


func _payload(m: Dictionary) -> PackedByteArray:
	var d := m.duplicate()
	d["k"] = "stage"
	d["v"] = SimLink.SCHEMA_VERSION
	return MsgPack.encode(d)


func test_simlink_passes_stage_messages() -> void:
	var got := []
	var cb := func(m: Dictionary): got.append(m)
	SimLink.stage_received.connect(cb)
	SimLink._on_payload(_payload({"job": "session", "id": 4, "code": "job", "stage": "세션 준비", "state": "start", "t": 0.0,
		"gen": 2, "expect": [{"code": "course", "stage": "코스 지도 읽기", "row": "코스", "dt": 0.9}], "expect_total": 4.6}))
	SimLink._on_payload(_payload({"job": "session", "id": 4, "code": "graph", "stage": "CUDA 그래프 캡처", "row": "시뮬",
		"state": "progress", "t": 3.2, "ratio": 0.4, "note": "물리", "gen": 2}))
	SimLink._on_payload(_payload({"job": "download", "id": 5, "code": "fetch", "stage": "저장 파일 받기", "row": "파일",
		"value": "p1a8 u250", "state": "progress", "t": 1.0, "ratio": 0.5, "note": "2.5 / 5.0 MB"}))
	SimLink.stage_received.disconnect(cb)
	eq(got.size(), 3, "stage 메시지 셋을 그대로 넘김")
	if got.size() == 3:
		eq(String(got[0].stage), "세션 준비", "일 이름")
		eq((got[0].expect as Array).size(), 1, "지난번 단계 표")
		near(float(got[1].ratio), 0.4, 1e-6, "진행 비율")
		eq(String(got[2].value), "p1a8 u250", "줄 값")
	eq(String(SimLink.stage_last.get("session", {}).get("code", "")), "graph", "일 종류마다 마지막 메시지(세션)")
	eq(String(SimLink.stage_last.get("download", {}).get("note", "")), "2.5 / 5.0 MB", "일 종류마다 마지막 메시지(받기)")
	eq(SimLink.status != "closed", true, "연결을 끊지 않음(모르는 종류·버전 오류 아님)")
