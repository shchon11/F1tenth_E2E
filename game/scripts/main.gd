## 앱의 흐름(M2): 메인 → 코스(고르기·편집) → 레이스 준비 → 주행 → 결과(바퀴 기록·다시 보기).
## 화면 전환, 카메라, 서버 메시지 배달만 한다. 장면(3D)은 모든 화면의 배경이다(디자인 A안).
## 기다림 표시(WaitMark, 4차 SPEC §1.1·§1.5): 앱을 켜고 서버에 붙는 동안 메인 화면 아래에 '연결 중'(끊기면 까닭 + 다시),
## 장면을 새로 읽는 동안(미리 보기) 오른쪽 아래에 '읽는 중', 다시 보기를 여는 동안 그 단추 자리에 '읽는 중  1 / 2'.
## 화면을 넘기는 기다림은 표시가 나타났으면 0.6 s를 채운 뒤에 넘긴다.
## 주 버튼 바로 가기(Space·게임패드 시작, SPEC §4-5): 초점이 어디 있든 그 화면의 주 버튼. 화면에 안내 없음.
## 자동 흐름(시험·캡처): --spec/--go-after(M1) 또는 --steps=<json>(M2: 화면 기다리기·클릭·끌기·키·글자·캡처를 차례로).
## (4차 SPEC §1) 출발 -> 세션 준비 -> 출발 직전 -> 주행: '출발'(또는 다시 달리기·시험 주행)을 누르면 서버에 세션을 만들게 하고
## (autostart 없이) 단계 메시지를 준비 화면에 보인다. 0.3 s 안에 끝나면 아무것도 바꾸지 않고 곧바로 주행 화면, 넘으면 단계 줄과
## 준비 시계(나타난 뒤 적어도 0.6 s). 그만 = 이 세션을 버린다(서버는 만드는 중에 명령을 읽지 않으므로, 다 만든 세션이 오면
## 앱이 무시한다). 실패 = 그 단계 줄에 사유 + 다시 · 뒤로. 끝나면 기둥이 사라지고 HUD + 숫자 3·2·1 뒤에 start.
extends Node

@onready var world: Node3D = $World
@onready var menu: Control = $UI/Menu
@onready var setup: Control = $UI/Setup
@onready var live: Control = $UI/Live
@onready var result_screen: Control = $UI/Result
@onready var courses: Control = $UI/Courses
@onready var editor: Control = $UI/Edit
@onready var replay: Control = $UI/Replay
@onready var garage: Control = $UI/Garage
@onready var records: Control = $UI/Records
@onready var new_course: Control = $UI/NewCourse
@onready var bag_import: Control = $UI/BagImport
@onready var train: Control = $UI/Train
@onready var settings: Control = $UI/Settings

var screen := ""
var last_spec: Dictionary = {}
var track: Dictionary = {}
var _flow_spec: Dictionary = {}
var _flow_applied := false
var _go_at := -1.0
var _run_at := -1.0
var _live_camera := "follow"
var _steps: Array = []
var _step_wait := -1.0
var _events_seen := {}
var _last_focus := {}
var _record_open := ""             # 기록에서 고른 세션: 그 결과가 오면 결과 화면으로
var _result_from := ""             # 결과 화면을 연 곳(records면 나가기·뒤로가 기록으로)
var _replay_from := ""
var courses_current := ""
## 세션 준비(4차 SPEC §1): 지금 준비 중인 요청 {t0, req, shown, shown_at, job, gen, ready}. 비면 준비 중 아님
var _prep: Dictionary = {}
var _sess_reqs := 0                # 보낸 세션 요청 수(서버는 차례로 하나씩 일을 시작한다 -> 일의 차례 = 요청 번호)
var _sess_jobs := 0                # 받은 세션 일 시작 수
var _job_req := {}                 # 일 id -> 요청 번호
var _cancelled := {}               # 그만한 요청 번호
var _cancelled_gens := {}          # 그만한 세션의 세대(늦게 온 session·track·state를 버림)
var _swallow: Array = []           # 그만한 일의 실패 글(뒤따르는 error 한 줄을 버림)
var _result_at := -1.0             # '끝' 1 s 뒤 결과 화면
var _live_blend := 0.4             # 주행 화면에 들어갈 때 카메라 옮기는 시간(준비 끝 = 0.8 s)
const PREP_SHOW_S := WaitMark.SHOW_S         # 준비 표시의 문턱도 모든 기다림과 같은 값
const PREP_MIN_S := WaitMark.MIN_S
## 기다림 표시: 서버에 붙기(메인 화면 아래) · 장면 읽기(오른쪽 아래, 미리 보기가 다 올 때까지)
var conn_wait: WaitMark
var scene_wait: WaitMark
var _preview_out := 0              # 답을 기다리는 미리 보기 요청 수
var _last_preview: Dictionary = {}
var _scene_recs := {}              # 기록 화면: 장면에 달린 선을 그릴 세션(record_get) id -> 답을 기다리는 수
const SCENE_SCREENS := ["main", "setup", "courses", "records", "edit"]


func _ready() -> void:
	get_tree().root.theme = Look.theme()
	for c in [menu, setup, live, result_screen, courses, editor, replay, garage, records, new_course, bag_import, train, settings]:
		(c as Control).theme = Look.theme()
	Keys.install()
	# (12-01 사용성) 누를 수 있는 것은 손 모양 커서, 낱말 목록·메뉴 줄은 초점 모양을 따라감(Kit.refresh_lit)
	for n in $UI.find_children("*", "BaseButton", true, false):
		_on_node_added(n)
	get_tree().node_added.connect(_on_node_added)
	SimLink.connected.connect(_on_connected)
	SimLink.disconnected.connect(_on_disconnected)
	SimLink.catalog_received.connect(_on_catalog)
	SimLink.preview_received.connect(_on_preview)
	SimLink.stage_received.connect(_on_stage)
	SimLink.session_received.connect(_on_session)
	SimLink.track_received.connect(_on_track)
	SimLink.state_received.connect(_on_state)
	SimLink.event_received.connect(_on_event)
	SimLink.result_received.connect(_on_result)
	SimLink.error_received.connect(_on_error)
	SimLink.data_received.connect(_on_data)
	SimLink.requested.connect(_on_requested)
	SimLink.request_error.connect(_on_request_error)
	_build_waits()
	menu.run_pressed.connect(func():
		_setup_back = "main"
		show_screen("setup"))
	menu.courses_pressed.connect(func(): show_screen("courses"))
	menu.garage_pressed.connect(func(): show_screen("garage"))
	menu.records_pressed.connect(func(): show_screen("records"))
	# M5: 훈련 -> 실행 하나 -> 체크포인트를 드라이버로 등록하면(원격은 받은 뒤) 그 실행의 코스·그 드라이버로 곧바로 달리기 준비
	# (4차 설계 §1.5 '받는 중': 다 받으면 드라이버로 등록하고 곧바로 달리기 준비로)
	menu.training_pressed.connect(func(): show_screen("train"))
	menu.settings_pressed.connect(func(): show_screen("settings"))
	settings.back_pressed.connect(func(): show_screen("main"))
	_gfx_start()
	train.back_pressed.connect(func(): show_screen("main"))
	train.world = world
	train.scene_course.connect(func(cid): _request_preview(cid, {"source": "none"}))
	train.camera.connect(func(mode): if screen == "train": world.set_camera(mode))
	train.run_driver.connect(func(did, cid):
		run_from_training(did, cid)
		show_screen("setup"))
	garage.back_pressed.connect(func(): show_screen("main"))
	garage.scene_changed.connect(_on_garage_scene)
	garage.cars_changed.connect(func():
		setup.set_cars(garage.cars)
		_on_pick(setup.pick))
	records.back_pressed.connect(func(): show_screen("main"))
	records.scene_course.connect(func(cid): _request_preview(cid, {"source": "none"}))
	records.open_result.connect(func(rid):
		_record_open = rid
		records.list_wait.begin(Copy.LOADING, ["record_get"])
		SimLink.request("record_get", {"id": rid}))
	records.replay.connect(func(rid):
		_replay_from = "records"
		records.replay_wait.begin(Copy.LOADING, ["replay"])
		SimLink.request("replay", {"id": rid}))
	menu.quit_pressed.connect(func(): App.finish())
	setup.go_pressed.connect(go)
	setup.back_pressed.connect(func(): _leave_setup())
	setup.pick_changed.connect(_on_pick)
	# (12-01) 주행 준비의 장애물 놓기: 위에서 보는 시점으로 들어가고 나오며, 고친 상자는 장면에 바로
	setup.world = world
	setup.placing_changed.connect(func(on): if screen == "setup": world.set_camera("plan" if on else "overview"))
	setup.boxes_edited.connect(func(b): world.set_edit_boxes(b))
	courses.focus_course.connect(func(cid): _request_preview(cid, {"source": "none"}))
	courses.picked.connect(func(cid):
		setup.choose(cid)
		show_screen("setup"))
	courses.edit_pressed.connect(_open_editor)
	# M4: 새로 만들기(빈 바닥 / 자동 생성 -> 편집), bag에서 가져오기
	new_course.world = world
	bag_import.world = world
	courses.new_pressed.connect(func(): show_screen("new"))
	courses.bag_pressed.connect(func(): show_screen("bag"))
	new_course.back_pressed.connect(func(): show_screen("courses"))
	new_course.edit_draft.connect(func(doc, how):
		show_screen("edit")
		editor.open_draft(doc, how)
		editor.focus_default())
	bag_import.back_pressed.connect(func(): show_screen("courses"))
	bag_import.run_with.connect(func(cid, car_id):
		setup.choose(cid)
		if car_id != "":
			setup.apply_spec({"car": car_id})
		show_screen("setup"))
	courses.back_pressed.connect(func(): show_screen("main"))
	editor.back_pressed.connect(func(): show_screen("courses"))
	editor.boxes_changed.connect(func(b): world.set_edit_boxes(b))
	editor.start_changed.connect(func(st): world.set_start_line(_start_line(st)))
	editor.test_drive.connect(func(cid, lid):
		setup.choose(cid, lid)
		go(setup.spec()))
	# M4: 호스를 고친 코스의 시험 주행 = 기준 드라이버(Follow-the-Gap), 실차 방식, 상자 없음
	editor.world = world
	editor.test_drive_ftg.connect(func(cid):
		setup.choose(cid)
		var sp: Dictionary = setup.spec()
		sp["driver"] = "ftg"
		sp["exec"] = "real"
		sp["boxes"] = {"source": "none", "count": 3}
		sp["remove_at_s"] = null
		go(sp))
	editor.course_switched.connect(func(cid):
		courses_current = cid
		_request_preview(cid, {"source": "none"}))
	live.camera_cycle.connect(func():
		_live_camera = world.next_camera()
		Prefs.set_value("camera", _live_camera)
		_send_focus())
	live.layer_toggled.connect(func(n, on): world.set_layer(n, on))
	live.bev_heading_changed.connect(func(h): world.cam.set_bev_heading(h))
	live.exit_pressed.connect(func():
		live.begin_end_wait()                     # 결과를 셈·저장하는 동안 '저장 중'(0.3 s 넘으면)
		SimLink.command("end"))
	setup.prep.cancel_pressed.connect(_prep_cancel)
	setup.prep.retry_pressed.connect(func():
		_prep = {}
		go(last_spec))
	setup.prep.back_pressed.connect(_prep_back)
	result_screen.again_pressed.connect(func(): go(last_spec))
	result_screen.change_pressed.connect(func(): show_screen("records" if _result_from == "records" else "setup"))
	result_screen.laps_opened.connect(func(open): if screen == "result": world.set_camera("plan" if open else "result"))
	result_screen.replay_pressed.connect(func():
		_replay_from = "result"
		result_screen.replay_wait.begin(Copy.LOADING, ["replay"])
		SimLink.request("replay", {"path": String((result_screen.result.get("files", {}) as Dictionary).get("replay", ""))}))
	replay.back_pressed.connect(func():
		if _replay_from == "records":
			show_screen("records")
			return
		world.build(track)
		show_screen("result"))
	replay.frame.connect(func(st):
		world.apply_state(st)
		live.on_state(st))
	replay.camera_cycle.connect(func():
		_live_camera = world.next_camera()
		live.focus = world.followed_car())
	if App.args.has("spec"):
		var parsed = JSON.parse_string(String(App.args["spec"]))
		if typeof(parsed) == TYPE_DICTIONARY:
			_flow_spec = parsed
	_live_camera = String(Prefs.get_value("camera", "follow"))
	if App.args.has("camera"):
		_live_camera = String(App.args["camera"])
	if App.args.has("steps"):
		var st = JSON.parse_string(FileAccess.get_file_as_string(String(App.args["steps"])))
		if typeof(st) == TYPE_ARRAY:
			_steps = st
	show_screen("main")
	var ep := App.server_endpoint()
	conn_wait.begin(Copy.CONNECTING, [], -1.0, 20.0)
	SimLink.open(String(App.arg("transport", "tcp")), ep[0], ep[1])


## 기다림 표시 둘(메인 화면의 연결, 장면 읽기). 화면 파일(main_menu.tscn)은 그대로 두고 여기서 붙인다
func _build_waits() -> void:
	conn_wait = WaitMark.make("connect", Vector2(Kit.TEXT_X, 1096))
	menu.add_child(conn_wait)
	scene_wait = WaitMark.make("scene", Vector2(1920 - Kit.TEXT_X, 1096), "right")
	scene_wait.theme = Look.theme()              # 화면들처럼(UI 층 바로 아래라 테마를 물려받지 않음)
	$UI.add_child(scene_wait)
	scene_wait.retry_pressed.connect(func():
		_preview_out = 0
		if not _last_preview.is_empty():
			SimLink.request("preview", _last_preview.duplicate()))


## 보낸 요청: 미리 보기면 장면 자리의 '읽는 중'
func _on_requested(op: String, fields: Dictionary) -> void:
	if op == "preview":
		_preview_out += 1
		_last_preview = fields.duplicate()
		if not scene_wait.is_waiting():
			scene_wait.begin(Copy.LOADING, ["preview", "record_get"])
	elif op == "record_get" and screen == "records" and String(fields.get("id", "")) != _record_open:
		var rid := String(fields.get("id", ""))       # 기록 화면: 고른 세션의 달린 선(장면 위)
		_scene_recs[rid] = int(_scene_recs.get(rid, 0)) + 1
		if not scene_wait.is_waiting():
			scene_wait.begin(Copy.LOADING, ["preview", "record_get"])


func _scene_answered() -> void:
	if _preview_out <= 0 and _scene_recs.is_empty():
		scene_wait.done()


func _on_request_error(op: String, _text: String) -> void:
	if op in ["preview", "record_get"]:
		_preview_out = 0                         # 장면 자리가 까닭 + 다시(WaitMark가 스스로)
		_scene_recs.clear()


## 기다림이 끝나면 화면을 넘긴다: 표시가 나타났으면 0.6 s를 채운 뒤(깜빡임 방지, 4차 SPEC §1.1)
func _after_wait(w: WaitMark, then: Callable) -> void:
	var left := w.done()
	if left > 0.0:
		get_tree().create_timer(left).timeout.connect(then)
	else:
		then.call()


func show_screen(name: String) -> void:
	var prev := screen
	if prev == "setup" and name != "setup" and setup.placing():
		setup.end_placing()                      # 다른 화면으로 가면 배치 상태도 끝
	screen = name
	menu.visible = name == "main"
	setup.visible = name == "setup"
	live.visible = name in ["live", "replay"]
	live.input_enabled = name == "live"
	result_screen.visible = name == "result"
	courses.visible = name == "courses"
	editor.visible = name == "edit"
	replay.visible = name == "replay"
	garage.visible = name == "garage"
	records.visible = name == "records"
	new_course.visible = name == "new"
	bag_import.visible = name == "bag"
	train.visible = name == "train"
	settings.visible = name == "settings"
	if not (name in ["edit", "new"]) and world.hose_editing:
		world.edit_hoses(false)                   # 앱이 그리던 호스를 거두고 서버 기하로
	if name != "garage":
		world.leave_garage()
	if name != "result" and name != "replay":
		if name != "records":
			_result_from = ""
	scene_wait.set_muted(not (name in SCENE_SCREENS))
	world.set_layer("lidar", name == "live" and bool(live.layers.lidar))
	world.set_layer("plan", name in ["live", "replay"] and bool(live.layers.plan))      # 다시 보기도(기록에 궤적이 있으면)
	match name:
		"main":
			world.set_camera("show")
			_reload_preview()
			menu.focus_default()
		"setup":
			if setup.prep_active():
				setup.focus_default()              # 준비 중: 카메라는 준비 길 그대로, 초점은 그만·다시만
			else:
				world.set_camera("overview")
				_reload_preview()
				setup.focus_default()
		"settings":
			settings.open()
			settings.focus_default()
		"courses":
			world.set_camera("overview")
			# 편집·새로 만들기·bag에서 돌아오면 거기 가기 전에 고른 코스 그대로(12-01), 메뉴에서 오면 지금 달리기 코스
			var keep: String = String(courses.focused_id()) if prev in ["edit", "new", "bag"] else ""
			courses.bind(SimLink.catalog.get("courses", []), keep if keep != "" else String(setup.pick.course))
			courses.focus_default()
		"edit":
			world.set_camera("plan")
		"live":
			world.set_camera(_live_camera, false, _live_blend)
			_live_blend = 0.4
		"result":
			world.set_camera("plan" if result_screen.page() == "laps" else "result")
		"replay":
			world.set_camera(_live_camera)
		"garage":
			world.enter_garage()
			world.set_camera("garage")
			garage.open(SimLink.catalog.get("cars", []), String(setup.pick.get("car", "")))
		"records":
			world.set_camera("overview")
			records.open()
		"new":
			world.set_camera("plan")
			new_course.open()
			new_course.focus_default()
		"bag":
			world.edit_hoses(false)
			bag_import.open(SimLink.catalog.get("cars", []))
		"train":
			train.open()
			world.set_camera(train.scene_camera())
	App.screen_entered(name)
	print("TENTH_SCREEN ", name)


func current_screen() -> String:
	return screen


func _request_preview(course_id: String, boxes: Dictionary) -> void:
	if SimLink.status != "connected" or course_id == "":
		return
	SimLink.request("preview", {"course": course_id, "boxes": boxes,
		"have": App.get_meta("geom_key", "") if world.preview_course == course_id else ""})


## 메뉴·준비로 돌아오면 장면을 세션 코스에서 미리 보기 코스로 되돌린다.
func _reload_preview() -> void:
	if SimLink.status == "connected" and not setup.pick.course.is_empty():
		setup._last_preview_key = ""
		setup._request_preview()


func _open_editor(cid: String) -> void:
	var c := {}
	for it in SimLink.catalog.get("courses", []):
		if String(it.id) == cid:
			c = it
	if c.is_empty():
		return
	show_screen("edit")
	var rm = setup.pick.remove_at_s
	editor.open(c, float(rm) if rm != null else 0.0)
	editor.focus_default()
	_request_preview(cid, {"source": "none"})


func _start_line(st: Dictionary) -> Dictionary:
	var pv_st: Dictionary = world.track.get("start", {})
	return {"x": st.x, "y": st.y, "yaw": st.yaw, "wl": pv_st.get("wl", 1.0), "wr": pv_st.get("wr", 1.0)}


func go(spec: Dictionary) -> void:
	if spec.is_empty() or not _prep.is_empty():
		return
	last_spec = spec.duplicate(true)
	live.show_banner("")
	_result_at = -1.0
	_sess_reqs += 1
	var now := App.elapsed_s()
	_prep = {"t0": now, "req": _sess_reqs, "shown": false, "shown_at": -1.0, "job": -1, "gen": -1, "ready": false}
	if setup.prep_active() and setup.prep.visible:
		_prep.shown = true                     # 실패 뒤 '다시': 단계 줄이 이미 보이는 채로 다시 센다
		_prep.shown_at = now
	setup.prep_begin(now)
	if screen != "setup":
		world.place_at_start()               # 다시 달리기·시험 주행: 준비 카메라가 출발선의 차로 내려오게
	world.begin_prep_camera(20.0)            # 시간은 일 시작(지난번 준비 시간)이 오면 맞춘다
	SimLink.start_session(spec, false)


func prep_active() -> bool:
	return not _prep.is_empty()


## 단계 메시지: 세션 준비만 준비 표시로(훈련 목록·내려받기 등은 각 화면이 SimLink.stage_last로 읽는다)
func _on_stage(st: Dictionary) -> void:
	if String(st.get("job", "")) == "replay":
		var w: WaitMark = records.replay_wait if _replay_from == "records" else result_screen.replay_wait
		w.job_stage(st)
		return
	if String(st.get("job", "")) != "session":
		return
	var code := String(st.get("code", ""))
	var state := String(st.get("state", ""))
	var jid := int(st.get("id", -1))
	if code == "job" and state == "start":
		_sess_jobs += 1
		_job_req[jid] = _sess_jobs
		if _cancelled.has(_sess_jobs):
			_cancelled_gens[int(st.get("gen", -1))] = true
	var rq := int(_job_req.get(jid, -1))
	if _cancelled.has(rq):
		if code == "job" and state == "end" and not bool(st.get("ok", true)):
			_swallow.append(String(st.get("error", "")))
		return
	if _prep.is_empty() or rq != int(_prep.req):
		return
	var now := App.elapsed_s()
	setup.prep.on_stage(st, now)
	if code == "job" and state == "start":
		_prep.job = jid
		_prep.gen = int(st.get("gen", -1))
		world.cam.set_prep_T(setup.prep.model.expected_s())
	elif code == "job" and state == "end":
		if bool(st.get("ok", false)):
			_prep.ready = true
		else:
			_prep_failed()


func _prep_failed() -> void:
	world.cam.prep_hold = true                # 카메라는 멈춘 자리에 선다
	if not bool(_prep.shown):
		_prep_show()
	setup.focus_default()


func _prep_show() -> void:
	_prep.shown = true
	_prep.shown_at = App.elapsed_s()
	if screen != "setup":
		show_screen("setup")
	setup.prep_show()


## 준비가 끝남: 기둥이 0.2 s에 사라지고 주행 화면(HUD 0.2 s) + 숫자. 카메라는 남은 길을 0.8 s에
func _prep_done() -> void:
	var shown := bool(_prep.shown)
	_prep = {}
	world.set_camera(_live_camera, false, 0.8)
	_live_blend = 0.8
	if shown:
		setup.prep_leave()
		get_tree().create_timer(PrepView.FADE_S).timeout.connect(_enter_live.bind(true))
	else:
		_enter_live(false)


func _enter_live(fade: bool) -> void:
	setup.prep_end()
	show_screen("live")
	if fade:
		live.modulate.a = 0.0
		create_tween().tween_property(live, "modulate:a", 1.0, PrepView.FADE_S)
	live.begin_countdown()


## 그만(Esc·Ⓑ·'그만'): 이 요청을 버리고 0.4 s에 달리기 화면으로(카메라가 왔던 길을 되돌아감). 고른 값은 그대로
func _prep_cancel() -> void:
	if _prep.is_empty():
		return
	_cancelled[int(_prep.req)] = true
	if int(_prep.gen) >= 0:
		_cancelled_gens[int(_prep.gen)] = true
	_prep = {}
	_prep_restore()


## 실패 뒤 '뒤로': 달리기 화면으로
func _prep_back() -> void:
	_prep = {}
	_prep_restore()


func _prep_restore() -> void:
	setup.prep_end()
	world.set_camera("overview", false, 0.4)
	if screen != "setup":
		show_screen("setup")
	else:
		_reload_preview()
		setup.focus_default()


## (M7-A 본선) 카메라가 따라가는 차를 HUD(속도·게이지)와 서버(그 차의 스캔·궤적)에 알린다
func _send_focus() -> void:
	var f: int = world.followed_car()
	live.focus = f
	if live.race and screen == "live":
		SimLink.command_with("focus", {"car": f})


func _on_connected(_info: Dictionary) -> void:
	menu.set_message("")
	setup.set_connected(true)
	if not conn_wait.is_waiting():
		conn_wait.begin(Copy.CONNECTING, [], -1.0, 20.0)     # 다시 붙음: 목록(catalog)이 올 때까지


func _on_disconnected(reason: String) -> void:
	if not _prep.is_empty() and not setup.prep.failed():
		setup.prep.fail_outside(reason, true, App.elapsed_s())     # 서버 응답 없음
		_prep_failed()
	_sess_reqs = 0
	_sess_jobs = 0
	_job_req = {}
	_preview_out = 0
	_scene_recs.clear()
	setup.set_connected(false)
	menu.set_message("")                         # 메인 화면은 연결 자리에 까닭 + 다시(WaitMark)
	if not conn_wait.failed():
		conn_wait.fail(reason)
	setup.set_message(reason)


func _on_catalog(cat: Dictionary) -> void:
	conn_wait.done()
	setup.bind_catalog(cat)
	if not _flow_spec.is_empty() and not _flow_applied:
		_flow_applied = true
		setup.apply_spec(_flow_spec)
		if App.args.has("go-after"):
			_run_at = App.elapsed_s() + float(App.args["go-after"]) * 0.5
			_go_at = App.elapsed_s() + float(App.args["go-after"])


func _on_pick(p: Dictionary) -> void:
	var cat: Dictionary = setup.catalog
	var name_of := func(items: Array, ident: String) -> String:
		for it in items:
			if String(it.id) == ident:
				return String(it.get("car_label", it.get("name", "—")))
		return "—"
	menu.bind_now(name_of.call(cat.get("cars", []), String(p.get("car", ""))), name_of.call(cat.get("courses", []), String(p.course)),
		name_of.call(cat.get("drivers", []), String(p.driver)))


func _on_preview(pv: Dictionary) -> void:
	_preview_out = maxi(_preview_out - 1, 0)
	_scene_answered()
	match screen:
		"main", "setup":
			if String(pv.get("course", "")) == String(setup.pick.course) and not setup.placing():
				if screen == "main":
					# (12-01) 메인 배경 = 출발 자리에 선 차와 코스만. 고른 배치의 장애물은 그리지 않음: 책임자 화면에서 저장된
					# 배치(출발 자리 검사에 걸린 '배치 1')의 장애물이 출발 자리의 차와 겹쳐 앞 범퍼가 상자를 뚫고 들어간 것처럼 보였다
					var bare: Dictionary = pv.duplicate()
					bare["boxes"] = []
					world.build_preview(bare)
				else:
					world.build_preview(pv)
					setup.bind_preview(pv)          # 막힌 장애물 표시·배치 상태의 바탕
		"records":
			world.build_preview(pv)
			world.set_camera("overview")
		"train":
			# (12-01) 관전에서 지도를 빠르게 바꾸면 사이 지도의 코스가 늦게 온다: 지금 지도의 것만 그림(그 사이 지도의 코스를 그리면
			# 다음 요청의 have(그린 기하)와 어긋나 앞 코스가 남을 수도 있다)
			var want: String = train.scene_course_id()
			if want != "" and String(pv.get("course", "")) != want:
				return
			world.build_preview(pv)
			world.set_camera(train.scene_camera())
		"courses":
			if String(pv.get("course", "")) == courses.focused_id():
				world.build_preview(pv)
				courses.set_stats(String(pv.course), pv.get("stats", {}))
				world.set_camera("overview")
		"edit":
			world.build_preview(pv)
			world.set_camera("plan")
			editor.bind_view(pv)
			world.set_edit_boxes(editor.doc.boxes)


func _on_data(kind: String, m: Dictionary) -> void:
	_events_seen["data:" + kind] = App.elapsed_s()
	if kind == "record" and _scene_recs.has(String(m.get("id", ""))):
		var rid := String(m.get("id", ""))
		_scene_recs[rid] = int(_scene_recs[rid]) - 1
		if int(_scene_recs[rid]) <= 0:
			_scene_recs.erase(rid)
		_scene_answered()
	if kind == "record" and _record_open != "" and String(m.get("id", "")) == _record_open:
		_record_open = ""
		_after_wait(records.list_wait, func():
			if screen != "records":
				return                           # 기다리는 동안 뒤로 나감
			_result_from = "records"
			if m.get("spec") is Dictionary:
				last_spec = (m.spec as Dictionary).duplicate(true)       # 다시 달리기 = 그 세션의 구성 그대로
			result_screen.bind(m, world.track)
			show_screen("result"))
		return
	if kind == "cars":
		SimLink.catalog["cars"] = m.get("items", [])
		return
	if kind == "replay":
		var from := screen
		var w: WaitMark = records.replay_wait if _replay_from == "records" else result_screen.replay_wait
		_after_wait(w, func():
			if screen != from or not (from in ["records", "result"]):
				return                           # 기다리는 동안 다른 화면으로 감
			var tr: Dictionary = m.get("track", {})
			world.build(tr)
			live.bind_session(m.get("session", {}))
			live.bind_track(tr)
			show_screen("replay")
			replay.open(m))


## 차고 장면: 갈래마다 카메라 자리, 센서 갈래는 바닥의 LiDAR 시야(값을 바꾸면 따라 움직임), 조향 갈래는 앞바퀴를 왼쪽 끝까지
func _on_garage_scene(mode: String, data: Dictionary) -> void:
	if screen != "garage":
		return
	world.set_camera(mode)
	world.garage_fog(mode)
	var lid := {"mount_x": data.mount_x, "mount_z": data.mount_z, "pitch": data.pitch, "yaw": data.yaw,
		"fov": data.fov, "range_max": data.range_max}
	# (M6-S) 360°·가림·3D 그림, (3단계) 그 기종의 실제 빔 표 점(scan_fast·scan_slow)
	for k in ["occlusion", "type", "vfov_min", "vfov_max", "channels", "pattern", "scan_fast", "scan_slow"]:
		if data.has(k):
			lid[k] = data[k]
	world.garage.set_lidar(lid)
	world.garage.set_fan_visible(mode == "garage_sensor")
	world.car_view.set_static_steer(float(data.steer_left) if mode == "garage_steer" else 0.0)


func _on_session(s: Dictionary) -> void:
	if _cancelled_gens.has(int(s.get("gen", -1))):
		return
	live.bind_session(s)
	_events_seen.clear()
	if not _prep.is_empty():
		return                                 # 준비 중: 주행 화면은 일이 끝난 뒤(_prep_done)
	if screen != "live":
		show_screen("live")


func _on_track(t: Dictionary) -> void:
	if not t.has("hoses") or _cancelled_gens.has(int(t.get("gen", -1))):
		return
	track = t
	world.build(t)
	if _prep.is_empty():
		world.set_camera(_live_camera, true)
	live.bind_track(t)
	live.emit_scene_layers()


func _on_state(st: Dictionary) -> void:
	if not _prep.is_empty() and int(st.get("gen", -2)) == int(_prep.gen) and String(st.get("status", "")) == "ready":
		world.apply_state(st)                  # 준비 중 새 세션의 차를 출발 자리에(카메라가 내려오는 곳)
	if screen != "live":
		return
	world.apply_state(st)
	live.on_state(st)
	var s := String(st.get("status", ""))
	if s in ["running", "finished", "paused"]:
		live.show_banner("")


func _on_event(ev: Dictionary) -> void:
	live.on_event(ev)
	var k := String(ev.get("type", ""))
	_events_seen[k] = App.elapsed_s()
	if k == "contact" and bool(ev.get("counted", true)) and screen == "live":
		world.contact_fx(float(ev.get("x", 0.0)), float(ev.get("y", 0.0)), bool(ev.get("hard", false)))
	elif k == "spin" and screen == "live":
		world.spin_fx(float(ev.get("x", 0.0)), float(ev.get("y", 0.0)))


func _on_result(res: Dictionary) -> void:
	result_screen.bind(res, track)
	if screen == "live":
		var left: float = live.end_wait.done()       # '저장 중'이 나타났으면 0.6 s를 채운 뒤 '끝'
		if left > 0.0:
			get_tree().create_timer(left).timeout.connect(func(): if screen == "live": live.show_end(1.0))
		else:
			live.show_end(1.0)                 # 4차 SPEC §1.4: '끝' 1.0 s 뒤 결과
		_result_at = App.elapsed_s() + left + 1.0
		return
	show_screen("result")


func _on_error(text: String) -> void:
	for i in _swallow.size():
		var w := String(_swallow[i])
		if w != "" and text.contains(w):
			_swallow.remove_at(i)
			return                             # 그만한 세션의 실패 글
	if not _prep.is_empty():
		if not setup.prep.failed():
			setup.prep.fail_outside(text, false, App.elapsed_s())    # 일 밖의 오류(명령 처리 실패 등)
			_prep_failed()
		print("TENTH_UI_ERROR ", text)
		return                                 # 실패는 그 단계 줄의 까닭에 이미 있다
	if screen == "live" and String(SimLink.state.get("status", "")) in ["building", "idle", ""]:
		show_screen("setup")
	if screen == "setup":
		setup.set_message(text)
	elif screen == "main":
		menu.set_message(text)
	elif screen in ["edit", "courses", "result"]:
		print("TENTH_UI_ERROR ", text)
	else:
		live.show_banner(text)


func _on_node_added(n: Node) -> void:
	if n is BaseButton:
		var b := n as BaseButton
		if b.mouse_default_cursor_shape == Control.CURSOR_ARROW:
			b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
		if b is Button and String((b as Button).theme_type_variation) in ["ListItem", "MenuItem"]:
			Kit.track_lit(b as Button)


## (12-01 사용성) 마우스로 쓰는 중이면(마지막 입력이 마우스) 초점을 억지로 되살리지 않는다: 빈 곳을 눌러 고름을 풀면 풀린 채로.
## 키보드·게임패드를 다시 쓰면 그 화면의 마지막 초점이 돌아온다(그 첫 방향키는 초점을 보이는 데만 쓴다).
var _mouse_mode := false


func _input(ev: InputEvent) -> void:
	if ev is InputEventMouseButton:
		var mb := ev as InputEventMouseButton
		_mouse_mode = true
		if mb.pressed and mb.button_index == MOUSE_BUTTON_XBUTTON1:
			# 마우스 뒤로 단추 = Esc(모든 화면의 뒤로·고름 풀기·일시정지가 Esc를 따른다)
			get_viewport().set_input_as_handled()
			_send_escape()
		return
	if ev is InputEventMouseMotion:
		if (ev as InputEventMouseMotion).relative.length() > 2.0:
			_mouse_mode = true
		return
	var key_like: bool = (ev is InputEventKey and (ev as InputEventKey).pressed) or (ev is InputEventJoypadButton and (ev as InputEventJoypadButton).pressed) \
		or (ev is InputEventJoypadMotion and absf((ev as InputEventJoypadMotion).axis_value) > 0.5)
	if not key_like or not _mouse_mode or ev.has_meta("synthetic"):
		return
	if screen == "setup" and setup.placing():
		return                                    # 장애물 놓기: 키(Space·Delete·[ ])는 배치에, 초점을 줄로 되돌리지 않음
	_mouse_mode = false
	if _screen_has_focus() or not _focus_screen():
		return
	_keep_focus()
	# 초점이 없던 화면: 첫 방향키·Enter는 초점을 다시 보이는 데만(엉뚱한 줄로 한 칸 옮기거나 누르지 않게)
	for a in ["ui_up", "ui_down", "ui_left", "ui_right", "ui_accept", "ui_focus_next", "ui_focus_prev"]:
		if ev.is_action_pressed(a):
			get_viewport().set_input_as_handled()
			return


func _send_escape() -> void:
	for pressed in [true, false]:
		var k := InputEventKey.new()
		k.keycode = KEY_ESCAPE
		k.physical_keycode = KEY_ESCAPE
		k.pressed = pressed
		k.set_meta("synthetic", true)
		Input.parse_input_event(k)


## 지금 화면 안에 초점이 있나
func _screen_has_focus() -> bool:
	var root := _screen_root()
	var fo := get_viewport().gui_get_focus_owner()
	return fo != null and fo.is_visible_in_tree() and (root.is_ancestor_of(fo) or fo == root)


## 초점을 되살리는 화면인가(_keep_focus와 같은 조건)
func _focus_screen() -> bool:
	if screen == "main":
		return false
	if screen in ["live", "replay"] and not (screen == "live" and live.pause_mode() != ""):
		return false
	if screen == "train" and train.page == "watch":
		return false                           # (12-01) 관전: 초점을 둘 줄이 없다(방향키 = 차·시점, 첫 키를 먹지 않음)
	return true


## 초점(흰 띠)은 늘 한 곳에 보이게: 지금 화면 안에 초점이 없으면(창 전환 등) 그 화면의 마지막/기본 초점으로. 마우스로 쓰는
## 중에는 되살리지 않는다(_mouse_mode).
func _keep_focus() -> void:
	if screen == "main":                 # 메인 화면은 M1 그대로(PM 11-29 정정)
		return
	if screen in ["live", "replay"] and not (screen == "live" and live.pause_mode() != ""):
		return
	if screen == "edit" and (editor.in_map or editor._naming):
		return
	if screen == "garage" and garage.is_naming():
		return
	if screen == "bag" and (bag_import.is_naming() or bag_import._dialog.visible):
		return
	if screen == "train" and (train.is_naming() or train.page == "watch"):
		return
	if screen == "setup" and setup.prep_active() and setup.prep.focus_target() == null:
		return                                 # 준비 중: 초점은 아무 데도(오래 걸리면 그만, 실패하면 다시)
	var root := _screen_root()
	var fo := get_viewport().gui_get_focus_owner()
	if fo != null and fo.is_visible_in_tree() and (root.is_ancestor_of(fo) or fo == root):
		_last_focus[screen] = fo
		return
	if _mouse_mode:
		return
	var last: Control = _last_focus.get(screen)
	if last != null and is_instance_valid(last) and last.is_visible_in_tree() and last.focus_mode != Control.FOCUS_NONE:
		last.grab_focus()
		return
	match screen:
		"setup": setup.focus_default()
		"courses": courses.focus_default()
		"edit": editor.focus_default()
		"result": result_screen.show_page(result_screen.page())
		"garage": garage.focus_default()
		"records": records.focus_default()
		"new": new_course.focus_default()
		"bag": bag_import.focus_default()
		"train": train.focus_default()
		"settings": settings.focus_default()
		"live": live._show_pause(live.pause_mode())


## (12-01) 그래픽 품질: 저장된 설정(~/.config/tenth/settings.json) -> 자동이면 GPU 이름으로 단계(처음·GPU가 바뀌었을 때) ->
## 적용. 실행 인자 --gfx=low|mid|high(측정·캡처)는 저장하지 않고 덮는다. 바뀌면 장면 효과·관전 차를 다시
## 끝날 때 Gfx(정적)가 쥔 이 장면의 콜백을 놓는다: 정적 변수가 해제된 장면을 가리킨 채 남으면 종료 때 힙이 깨졌다(12-01, 내장 AMD
## GPU에서 앱이 끝날 때마다 "corrupted size vs. prev_size"로 죽어 표준 출력이 사라짐)
func _exit_tree() -> void:
	Gfx.changed_cb.clear()


## (12-01 책임자) 훈련 화면 '달려 보기': 바로 달리지 않고 달리기 준비 화면을 연다. 드라이버 = 그 실행의 고른 지점(등록한 것),
## 코스 = 그 실행의 코스, 나머지(차·실행·방식·시간·상자)는 마지막에 쓴 값 그대로. 초점은 '출발'(show_screen이 setup.focus_default).
## 뒤로(Esc) = 훈련 화면의 같은 자리
var _setup_back := "main"


func run_from_training(did: String, cid: String) -> void:
	if cid != "":
		setup.choose(cid)
	setup.apply_spec({"driver": did})
	_setup_back = "train"


func _leave_setup() -> void:
	var to := _setup_back
	_setup_back = "main"
	show_screen(to)


func _gfx_start() -> void:
	Gfx.ensure_loaded()
	Gfx.auto_pick(RenderingServer.get_video_adapter_name())
	var g := String(App.arg("gfx", ""))
	if g in Gfx.LEVELS:
		Gfx.override = (Gfx.PRESETS[g] as Dictionary).duplicate()
	Gfx.changed_cb.append(func():
		world.apply_gfx()
		var fv: Variant = train.get("fleet")
		if fv != null and is_instance_valid(fv):
			fv.set_mode(String(Gfx.item("fleet"))))
	Gfx.apply()


func _process(_dt: float) -> void:
	_keep_focus()
	# (12-01) 자동 품질: 주행·관전 중 화면이 계속 60 fps 아래면 한 단계 내림(Gfx.watch_frame)
	if screen == "live" or (screen == "train" and String(train.get("page")) == "watch"):
		Gfx.watch_frame(Time.get_ticks_usec(), _dt * 1000.0)
	if not _prep.is_empty():
		var now := App.elapsed_s()
		if not bool(_prep.shown) and now - float(_prep.t0) >= PREP_SHOW_S and not bool(_prep.ready):
			_prep_show()
		if bool(_prep.ready) and (not bool(_prep.shown) or now - float(_prep.shown_at) >= PREP_MIN_S):
			_prep_done()
	if _result_at > 0.0 and App.elapsed_s() >= _result_at:
		_result_at = -1.0
		if screen == "live":
			show_screen("result")
	if _run_at > 0.0 and App.elapsed_s() >= _run_at:
		_run_at = -1.0
		show_screen("setup")
	if _go_at > 0.0 and App.elapsed_s() >= _go_at:
		_go_at = -1.0
		print("TENTH_FLOW_GO ", JSON.stringify(setup.spec()))
		go(setup.spec())
	_run_steps()


func _primary() -> Button:
	match screen:
		"main":
			return menu.get_node("%Run")
		"setup":
			return setup.primary_button()
		"courses":
			return courses.primary_button()
		"edit":
			return editor.primary_button()
		"result":
			return result_screen.primary_button()
		"garage":
			return garage.primary_button()
		"records":
			return records.primary_button()
		"new":
			return new_course.primary_button()
		"bag":
			return bag_import.primary_button()
		"train":
			return train.primary_button()
		"settings":
			return settings.primary_button()
	return null


func _unhandled_input(ev: InputEvent) -> void:
	if ev.is_action_pressed("ui_primary") and screen in ["main", "setup", "courses", "edit", "result", "garage", "records", "new", "bag", "train"]:
		var fo := get_viewport().gui_get_focus_owner()
		if fo is LineEdit:
			return
		var b := _primary()
		if b != null and not b.disabled and b.is_visible_in_tree():
			b.emit_signal("pressed")
			get_viewport().set_input_as_handled()
			return
	if screen == "setup" and ev.is_action_pressed("ui_cancel"):
		if setup.placing():
			setup.end_placing()                  # 배치 상태에서 나옴(원래 시점)
			get_viewport().set_input_as_handled()
			return
		if setup.prep_active():
			if setup.prep.failed():
				_prep_back()
			else:
				_prep_cancel()
			get_viewport().set_input_as_handled()
			return
		_leave_setup()
	elif screen == "courses" and ev.is_action_pressed("ui_cancel"):
		show_screen("main")
	elif ev.is_action_pressed("app_quit"):
		App.finish()


# ------------------------------------------------------------------ 자동 흐름(--steps)
## 단계(차례로): {"wait_screen": 이름} {"wait_event": 종류} {"wait_status": 상태} {"sleep": 초} {"shot": 이름}
## {"action": 동작} {"click": [x, y]} {"click_rel": [앞 m, 왼쪽 m]}(출발 자리 기준 코스 위 점) {"drag_rel": [[앞, 왼], [앞, 왼]]}
## {"rdrag_rel": [[앞, 왼], 가로 px]} {"dclick_rel": [앞, 왼]} {"wheel_rel": [앞, 왼, 칸]} {"key": "Delete"} {"type": "글자"} {"layers": {...}} {"seek": 초} {"quit": true}
## {"camera": 시점}(확인용 wheel 포함) {"burst": [길이 초, 간격 초, 가로 px, 폴더]}(지금부터 연속 캡처).
## M4: {"click_sim": [x, y]} {"rclick_sim": [x, y]} {"drag_sim": [[x, y], [x, y]]}(시뮬 좌표, 편집 화면) {"hose_drag": [x, y, dx, dy]}
## (그 자리 호스를 통째로 끌기) {"wait_data": 종류}(서버 자료 메시지가 올 때까지, 예: course_saved).
## 클릭·끌기는 실제 입력 이벤트로 넣는다(viewport.push_input, 1920×1200 화면 좌표). "then": 다음 단계까지 기다릴 초.
func _run_steps() -> void:
	if _steps.is_empty():
		return
	var now := App.elapsed_s()
	if _step_wait > 0.0 and now < _step_wait:
		return
	_step_wait = -1.0
	var s: Dictionary = _steps[0]
	if s.has("wait_screen"):
		if screen != String(s.wait_screen):
			return
	elif s.has("wait_event"):
		if not _events_seen.has(String(s.wait_event)):
			return
	elif s.has("wait_bag"):
		if bag_import.page != String(s.wait_bag):
			return
	elif s.has("wait_data"):
		if not _events_seen.has("data:" + String(s.wait_data)):
			return
		_events_seen.erase("data:" + String(s.wait_data))
	elif s.has("wait_status"):
		if String(SimLink.state.get("status", "")) != String(s.wait_status):
			return
	elif s.has("sleep"):
		_steps.pop_front()
		_step_wait = now + float(s.sleep)
		return
	elif s.has("shot"):
		App.shot(String(s.shot))
	elif s.has("action"):
		for pressed in [true, false]:
			var e := InputEventAction.new()
			e.action = String(s.action)
			e.pressed = pressed
			Input.parse_input_event(e)
	elif s.has("click") or s.has("dclick") or s.has("rclick") or s.has("move") or s.has("wheel") or s.has("mouse_back"):
		# 마우스 흉내(12-01 사용성): 대상 = [x, y] | "버튼 글" | {"row": 값 줄 열쇠, "part": "next"|"prev"} | {"item": 글}
		# move = 올리기만, click / dclick(두 번 누름) / rclick, wheel = 칸 수(+ 아래, − 위) + "at": 대상, mouse_back = 뒤로 단추
		var t: Variant = s.get("click", s.get("dclick", s.get("rclick", s.get("move", s.get("at", s.get("mouse_back", null))))))
		var p: Variant = _target(t)
		if p == null:
			print("TENTH_STEP_MISS ", JSON.stringify(s))
		elif s.has("move"):
			_hover(p)
		elif s.has("wheel"):
			_hover(p)
			for k in absi(int(s.wheel)):
				_mouse(p, MOUSE_BUTTON_WHEEL_DOWN if int(s.wheel) > 0 else MOUSE_BUTTON_WHEEL_UP, true)
				_mouse(p, MOUSE_BUTTON_WHEEL_DOWN if int(s.wheel) > 0 else MOUSE_BUTTON_WHEEL_UP, false)
		elif s.has("dclick"):
			_hover(p)
			_click(p, MOUSE_BUTTON_LEFT)
			_mouse(p, MOUSE_BUTTON_LEFT, true, true)
			_mouse(p, MOUSE_BUTTON_LEFT, false)
		elif s.has("mouse_back"):
			_hover(p)
			_click(p, MOUSE_BUTTON_XBUTTON1)
		else:
			_hover(p)
			_click(p, MOUSE_BUTTON_RIGHT if s.has("rclick") else MOUSE_BUTTON_LEFT)
	elif s.has("probe"):
		_probe(String(s.probe))
	elif s.has("click_rel"):
		_click(_rel(s.click_rel), MOUSE_BUTTON_LEFT)
	elif s.has("dclick_rel"):                       # (12-01) 출발 자리 기준 코스 위 점을 두 번 누름
		var q := _rel(s.dclick_rel)
		_click(q, MOUSE_BUTTON_LEFT)
		_mouse(q, MOUSE_BUTTON_LEFT, true, true)
		_mouse(q, MOUSE_BUTTON_LEFT, false)
	elif s.has("wheel_rel"):                        # [앞, 왼, 칸 수(+ 아래 = 축소, − 위 = 확대)]
		var q := _rel([s.wheel_rel[0], s.wheel_rel[1]])
		_hover(q)
		for k in absi(int(s.wheel_rel[2])):
			_mouse(q, MOUSE_BUTTON_WHEEL_DOWN if int(s.wheel_rel[2]) > 0 else MOUSE_BUTTON_WHEEL_UP, true)
			_mouse(q, MOUSE_BUTTON_WHEEL_DOWN if int(s.wheel_rel[2]) > 0 else MOUSE_BUTTON_WHEEL_UP, false)
	elif s.has("click_sim"):
		_click(editor._to_screen(Vector2(float(s.click_sim[0]), float(s.click_sim[1]))), MOUSE_BUTTON_LEFT)
	elif s.has("rclick_sim"):
		_click(editor._to_screen(Vector2(float(s.rclick_sim[0]), float(s.rclick_sim[1]))), MOUSE_BUTTON_RIGHT)
	elif s.has("drag_sim"):
		_drag(editor._to_screen(Vector2(float(s.drag_sim[0][0]), float(s.drag_sim[0][1]))),
			editor._to_screen(Vector2(float(s.drag_sim[1][0]), float(s.drag_sim[1][1]))), MOUSE_BUTTON_LEFT)
	elif s.has("hose_click") or s.has("hose_point_drag"):
		# 호스 조절점(호스 번호, 점 번호)을 실제 클릭·끌기로: 고르지 않은 호스는 첫 클릭이 호스를 고른다
		var a: Array = s.get("hose_click", s.get("hose_point_drag", []))
		var hp: Vector2 = (editor.hd.hoses[int(a[0])].pts as PackedVector2Array)[int(a[1])]
		if s.has("hose_click"):
			_click(editor._to_screen(hp), MOUSE_BUTTON_LEFT)
		else:
			_drag(editor._to_screen(hp), editor._to_screen(hp + Vector2(float(a[2]), float(a[3]))), MOUSE_BUTTON_LEFT)
	elif s.has("setup_saved"):
		# 방금 저장한 코스(편집 화면의 코스)를 준비 화면에서 고르고 구성 값을 넣는다
		setup.choose(String(editor.course.get("id", "")))
		setup.apply_spec(s.setup_saved)
		show_screen("setup")
	elif s.has("bag_path"):
		bag_import.choose(String(s.bag_path))
	elif s.has("bag_save_as"):
		bag_import.save_as(String(s.bag_save_as[0]), String(s.bag_save_as[1]))
	elif s.has("hose_drag"):
		# 호스 통째 옮기기: (x, y) 가까운 호스 곡선의 조절점 사이 한 점을 잡아 (dx, dy)만큼 끈다(실제 끌기)
		var a: Vector2 = editor.hose_grab_point(Vector2(float(s.hose_drag[0]), float(s.hose_drag[1])))
		_drag(editor._to_screen(a), editor._to_screen(a + Vector2(float(s.hose_drag[2]), float(s.hose_drag[3]))), MOUSE_BUTTON_LEFT)
	elif s.has("drag_rel"):
		_drag(_rel(s.drag_rel[0]), _rel(s.drag_rel[1]), MOUSE_BUTTON_LEFT)
	elif s.has("rdrag_rel"):
		var p := _rel(s.rdrag_rel[0])
		_drag(p, p + Vector2(float(s.rdrag_rel[1]), 0), MOUSE_BUTTON_RIGHT)
	elif s.has("key"):
		var k := InputEventKey.new()
		k.keycode = OS.find_keycode_from_string(String(s.key))
		k.physical_keycode = k.keycode
		k.pressed = true
		Input.parse_input_event(k)
		var ku := k.duplicate()
		ku.pressed = false
		Input.parse_input_event(ku)
	elif s.has("type"):
		for ch in String(s.type):
			var k2 := InputEventKey.new()
			k2.unicode = ch.unicode_at(0)
			k2.pressed = true
			Input.parse_input_event(k2)
			var k3 := k2.duplicate()
			k3.pressed = false
			Input.parse_input_event(k3)
	elif s.has("press"):
		var b := _find_button(String(s.press))
		if b == null:
			print("TENTH_STEP_MISS ", JSON.stringify(s))
		else:
			_click(_center(b), MOUSE_BUTTON_LEFT)
	elif s.has("press_row") or s.has("press_row_prev") or s.has("focus_row"):
		var key := String(s.get("press_row", s.get("press_row_prev", s.get("focus_row", ""))))
		var r := _find_row(key)
		if r == null:
			print("TENTH_STEP_MISS ", JSON.stringify(s))
		elif s.has("focus_row"):
			r.grab_focus()               # Tab으로 옮긴 것과 같다(줄을 누르면 값이 한 칸 넘어가므로 누르지 않는다)
		else:
			# 값 줄의 화살표(마우스를 올리면 보인다)를 실제 클릭으로 누른다
			var arrow: Control = r.get_node("H/Next" if s.has("press_row") else "H/Prev")
			for k in int(s.get("n", 1)):
				_click(_center(arrow), MOUSE_BUTTON_LEFT)
	elif s.has("layers"):
		live.set_layers_temp(s.layers)
	elif s.has("spec"):
		setup.apply_spec(s.spec)
	elif s.has("fleet_style"):
		train.set_fleet_style(String(s.fleet_style))
	elif s.has("gfx"):
		# (12-01) 그래픽 품질(측정·캡처): 단계 이름("low" | "mid" | "high") 또는 항목 {열쇠: 값}. 저장하지 않음
		Gfx.override = Gfx.PRESETS.get(String(s.gfx), {}).duplicate() if typeof(s.gfx) == TYPE_STRING else (s.gfx as Dictionary).duplicate()
		Gfx.apply()
	elif s.has("train_view"):
		train.set_watch_camera(String(s.train_view))     # (12-01) 관전 시점(다음 관전도 이 시점으로 시작)
	elif s.has("train_click_car"):
		# (12-01) 관전: 따라갈 수 있는 차 가운데 n번째(지금 따라가는 차 말고)의 화면 자리를 실제로 누른다
		var cp: Variant = train.car_screen(int(s.train_click_car))
		if cp == null:
			print("TENTH_STEP_MISS ", JSON.stringify(s))
		else:
			_click(cp, MOUSE_BUTTON_LEFT)
	elif s.has("screen"):
		show_screen(String(s.screen))          # 자동 흐름: 메뉴가 흐린 화면(차고·기록 확인 전)도 바로 연다
	elif s.has("diag"):
		_diag(String(s.diag))
	elif s.has("bev_heading"):
		live.set_bev_heading(String(s.bev_heading))
	elif s.has("camera"):
		world.set_camera(String(s.camera), true)
		_send_focus()
	elif s.has("burst"):
		var b: Array = s.burst
		App.start_burst(screen, float(b[0]), float(b[1]), int(b[2]) if b.size() > 2 else 960,
			String(b[3]) if b.size() > 3 else "burst")
	elif s.has("seek"):
		replay.seek(replay.t0 + float(s.seek))
		replay.playing = bool(s.get("play", false))
	elif s.has("quit"):
		App.finish()
	elif s.has("net_delay"):
		SimLink.net_delay = maxf(float(s.net_delay), 0.0)      # 느린 연결 흉내(받은 메시지를 그만큼 늦게)
	print("TENTH_STEP ", JSON.stringify(s))
	_steps.pop_front()
	_step_wait = now + float(s.get("then", 0.25))


## 진단용(자동 흐름 {"diag": 이름}): 장면 요소를 하나씩 끄고 캡처해 화면 얼룩의 원인을 가린다
func _diag(name: String) -> void:
	var env: Environment = world.get_node("WorldEnvironment").environment
	match name:
		"no_fill": (world.get_node("Fill") as Light3D).visible = false
		"no_sun": (world.get_node("Sun") as Light3D).visible = false
		"no_shadow": (world.get_node("Sun") as Light3D).shadow_enabled = false
		"no_ui": ($UI as CanvasLayer).visible = false
		"ui_on": ($UI as CanvasLayer).visible = true
		"no_msaa": get_viewport().msaa_3d = Viewport.MSAA_DISABLED
		"sun_top": (world.get_node("Sun") as Node3D).rotation = Vector3(-PI / 2.0, 0.0, 0.0)
		"shadow_state": print("TENTH_DIAG shadow=", (world.get_node("Sun") as Light3D).shadow_enabled, " proj=", world.cam.projection)
		"no_floor":
			var f := world.track_view.get_node_or_null("floor") as Node3D
			if f:
				f.visible = false
		"no_ambient": env.ambient_light_energy = 0.0
		"no_lane", "no_grain", "no_grid":
			var fl := world.track_view.get_node_or_null("floor") as MeshInstance3D
			if fl and fl.material_override is ShaderMaterial:
				var sm := fl.material_override as ShaderMaterial
				if name == "no_lane":
					sm.set_shader_parameter("has_mask", 0.0)
				elif name == "no_grid":
					sm.set_shader_parameter("grid_amount", 0.0)
				else:
					sm.set_shader_parameter("grain_amount", 0.0)
		"no_tonemap": env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
		"no_ssao": env.ssao_enabled = false
		"no_ssr": env.ssr_enabled = false
		"no_glow": env.glow_enabled = false
		"no_fog": env.fog_enabled = false
		"no_hoses":
			for c in world.track_view.get_children():
				if String(c.name) != "floor":
					(c as Node3D).visible = false
		"lidar_state":           # (M6-S) 빔 수·각도 머리·점 수·뒤 90°의 점·새 프레임 간격(센서 주기 확인)
			print("TENTH_DIAG lidar ", JSON.stringify(world.lidar_view.stats()), " cloud ", JSON.stringify(world.cloud_view.stats()))
	print("TENTH_DIAG ", name)


func _screen_root() -> Control:
	return {"main": menu, "setup": setup, "courses": courses, "edit": editor, "live": live, "result": result_screen,
		"replay": replay, "garage": garage, "records": records, "new": new_course, "bag": bag_import, "train": train}.get(screen, menu)


func _find_button(text: String, any_state: bool = false) -> Button:
	for c in _screen_root().find_children("*", "Button", true, false):
		var b := c as Button
		# (12-01) 글을 자식 이름표로 그리는 줄(훈련 실행 줄: 이름 + 네 목표 + 아랫줄)은 meta "label"
		var bt := b.text if b.text != "" else String(b.get_meta("label", ""))
		if bt == text and b.is_visible_in_tree() and (any_state or not b.disabled):
			return b
	return null


func _find_row(key: String) -> ValueRow:
	for c in _screen_root().find_children("*", "Button", true, false):
		if c is ValueRow and (c as ValueRow).key == key and (c as Control).is_visible_in_tree():
			return c
	return null


func _center(c: Control) -> Vector2:
	return c.get_global_rect().get_center()


## 편집 화면: 출발 자리에서 앞 a[0] m, 왼쪽 a[1] m인 코스 위 점의 화면 좌표
func _rel(a: Array) -> Vector2:
	var st: Dictionary = world.track.get("start", {})
	var yaw := float(st.get("spawn_yaw", st.get("yaw", 0.0)))
	var base := Vector2(float(st.get("spawn_x", 0.0)), float(st.get("spawn_y", 0.0)))
	var p := base + Vector2(cos(yaw), sin(yaw)) * float(a[0]) + Vector2(-sin(yaw), cos(yaw)) * float(a[1])
	return editor._to_screen(p)


func _click(p: Vector2, button: int) -> void:
	_mouse(p, button, true)
	_mouse(p, button, false)


func _drag(a: Vector2, b: Vector2, button: int) -> void:
	_mouse(a, button, true)
	for k in range(1, 9):
		var mm := InputEventMouseMotion.new()
		var q := a.lerp(b, float(k) / 8.0)
		mm.position = q
		mm.global_position = q
		mm.relative = (b - a) / 8.0
		mm.button_mask = MOUSE_BUTTON_MASK_LEFT if button == MOUSE_BUTTON_LEFT else MOUSE_BUTTON_MASK_RIGHT
		get_viewport().push_input(mm, true)
	_mouse(b, button, false)


func _mouse(p: Vector2, button: int, pressed: bool, double: bool = false) -> void:
	var mb := InputEventMouseButton.new()
	mb.button_index = button
	mb.pressed = pressed
	mb.double_click = double
	mb.factor = 1.0
	mb.position = p
	mb.global_position = p
	if pressed and button == MOUSE_BUTTON_LEFT:
		mb.button_mask = MOUSE_BUTTON_MASK_LEFT
	get_viewport().push_input(mb, true)


var _mouse_at := Vector2(1300, 600)


## 마우스를 그 자리로(움직임 이벤트 한 번): 올려놓은 컨트롤이 바뀐다
func _hover(p: Vector2) -> void:
	get_viewport().notification(Viewport.NOTIFICATION_VP_MOUSE_ENTER)
	var mm := InputEventMouseMotion.new()
	mm.position = p
	mm.global_position = p
	mm.relative = p - _mouse_at
	_mouse_at = p
	get_viewport().push_input(mm, true)


## 자동 흐름의 마우스 대상 -> 화면 좌표(못 찾으면 null)
func _target(t: Variant) -> Variant:
	if t is Array and (t as Array).size() >= 2:
		return Vector2(float(t[0]), float(t[1]))
	if t is bool or t == null:
		return _mouse_at
	if t is String:
		var b := _find_button(String(t), true)
		return _center(b) if b != null else null
	if t is Dictionary:
		var d: Dictionary = t
		if d.has("row"):
			var r := _find_row(String(d.row))
			if r == null:
				return null
			match String(d.get("part", "")):
				"next": return _center(r.get_node("H/Next"))
				"prev": return _center(r.get_node("H/Prev"))
				"value": return _center(r.get_node("H/Value"))
			return _center(r) + Vector2(float(d.get("dx", 0.0)), float(d.get("dy", 0.0)))
		if d.has("item"):
			var b2 := _find_button(String(d.item), true)
			return (_center(b2) + Vector2(float(d.get("dx", 0.0)), float(d.get("dy", 0.0)))) if b2 != null else null
	return null


## 자동 흐름 {"probe": 이름표}: 지금 화면·초점·올려놓은 것·고른 값을 로그 한 줄로(마우스 사용성 확인)
func _probe(tag: String) -> void:
	var fo := get_viewport().gui_get_focus_owner()
	var hov := get_viewport().gui_get_hovered_control()
	var desc := func(c: Control) -> String:
		if c == null:
			return ""
		if c is ValueRow:
			return "row:" + (c as ValueRow).key
		if c is Button:
			return "button:" + (c as Button).text
		return c.get_class() + ":" + String(c.name)
	var out := {"tag": tag, "screen": screen, "focus": desc.call(fo), "hover": desc.call(hov)}
	match screen:
		"courses":
			out["course"] = courses.focused_id()
		"setup":
			out["pick"] = {"course": setup.pick.course, "driver": setup.pick.driver, "car": setup.pick.car, "rules": setup.pick.rules,
				"duration_s": setup.pick.duration_s, "boxes": setup.pick.boxes}
		"garage":
			out["page"] = garage.page
			out["pending"] = garage.pending.duplicate()
			out["scroll"] = garage._scroll.scroll_vertical
		"records":
			out["record"] = records.focused
		"train":
			out["page"] = train.page
			out["run"] = train.focused
			out["watch"] = train.watch.duplicate()
			out["view"] = train.watch_cam
			if train.fleet != null:
				out["fleet"] = train.fleet.perf()
			out["courses"] = (train.fleet_last.get("courses", []) as Array).map(
				func(c): return "%s:%d" % [String(c.get("id", "")), int(c.get("n", 0))])
			out["ck"] = train.ck_u
			if train.page == "watch":
				# (12-01 지도 바꾸기) 그린 코스 · 마지막으로 쓴 묶음의 지도 · 오른쪽 위 글 · 기다림, 그린 차 가운데 그린 코스의 차로 위에 선 몫
				out["scene"] = world.preview_course
				out["batch"] = String(train.fleet_last.get("course", ""))
				out["top"] = {"course": train._w_vals.course.text, "car": train._w_vals.car.text}
				out["wait"] = String(train.watch_wait.word) if train.watch_wait.is_waiting() else ""
				out["follow_shown"] = world.car_view.visible
				# (12-02) 그래프 판: 켜짐 · 보는 학습의 추이 길이 · 겹친 선(이름) · 세로선 · 비교 목록(이름: 켬) · 판의 기다림 · 그 코스
				var g: TrendGraphs = train._w_graphs
				out["panel"] = {"on": train._w_panel.visible, "own": (g.own.get("update", []) as Array).size(),
					"lines": g.overlays.map(func(o): return String(o.name)), "sel_u": g.sel_u, "course": train.watch_course(),
					"rows": train._w_cmp_list.get_children().map(func(b): return "%s:%s" % [String(b.get_meta("label")), str(b.get_meta("on"))]),
					"picking": train._w_picking, "wait": String(train.w_trend_wait.shown_word()) if train.w_trend_wait.phase != "idle" else "",
					"full_region": str(world.cam.full_region)}
				if train.fleet != null:
					var d: Dictionary = train.fleet.drawn()
					out["drawn"] = (d.get("x", PackedFloat32Array()) as PackedFloat32Array).size()
					out["on_lane"] = _on_lane(d, world.track.get("lane", {}))
	var armed: Array = []
	for c in _screen_root().find_children("*", "Button", true, false):
		if c is ValueRow and (c as ValueRow).get("armed") == true:
			armed.append((c as ValueRow).key)
	out["armed"] = armed
	out["gfx"] = {"quality": Gfx.get_value("quality"), "level": Gfx.level(), "override": Gfx.override,
		"recent": App.recent_stats(4.0), "adapter": RenderingServer.get_video_adapter_name()}
	print("TENTH_PROBE ", JSON.stringify(out))


## 차 자리 {x, y} 가운데 코스 바닥의 차로 마스크(미리 보기 lane: 줄 = y, 칸 = x) 위에 있는 몫. 차가 없거나 마스크가 없으면 −1
static func _on_lane(d: Dictionary, lane: Dictionary) -> float:
	var xs: PackedFloat32Array = d.get("x", PackedFloat32Array())
	var ys: PackedFloat32Array = d.get("y", PackedFloat32Array())
	var shape: Array = lane.get("shape", [])
	var data: PackedByteArray = lane.get("data", PackedByteArray())
	if xs.is_empty() or shape.size() != 2 or data.size() != int(shape[0]) * int(shape[1]):
		return -1.0
	var o: Array = lane.get("origin", [0, 0])
	var cell := float(lane.get("cell", 0.05))
	var on := 0
	for i in mini(xs.size(), ys.size()):
		var c := int(floor((xs[i] - float(o[0])) / cell))
		var r := int(floor((ys[i] - float(o[1])) / cell))
		if r >= 0 and c >= 0 and r < int(shape[0]) and c < int(shape[1]) and data[r * int(shape[1]) + c] > 0:
			on += 1
	return snappedf(float(on) / float(xs.size()), 0.01)
