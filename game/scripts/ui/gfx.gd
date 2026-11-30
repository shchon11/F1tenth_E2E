## 그래픽 품질과 앱 설정(12-01 책임자: "다른 게임들처럼 그래픽 품질을 설정할 수 있게 하자. 고퀄·저퀄 모드들도").
## 저장: ~/.config/tenth/settings.json(실행기도 auto_update를 여기서 읽는다). 시험(Prefs.memory_only)·화면 밖 캡처는 파일을 쓰지 않는다.
##
## 단계(낮음 / 중간 / 높음)마다 묶인 항목 = 이 앱에서 실제로 비용이 드는 것(12-01 이 PC 5060 노트북에서 잼, docs/tenth_app.md):
##   렌더 배율(3D 해상도, FSR로 키움) · 그림자(끔 / 낮음 2048 / 높음 4096) · 안티에일리어싱(MSAA 끔 / 2× / 4×) ·
##   화면 효과(반사 SSR · 그늘 SSAO · 빛 번짐) · 관전 차(상자 / 단순화 모형 / 모형)
## 재 보니 비용이 거의 없어 묶지 않은 것: 벽(호스) 메시 세밀도, LiDAR 점 구름 밀도, 계획 궤적의 세밀도(GPU 0.1 ms 안팎).
## 자동(기본): 처음 켤 때와 GPU가 바뀌었을 때 GPU 이름으로 단계를 고르고(auto_pick), 주행·관전 중 화면이 계속 60 fps 아래면
## (최근 2 s 평균이 DOWN_MS를 4 s 넘게) 한 단계 내린다. 저절로 올리지는 않는다(오락가락 금지; 다시 '자동'을 고르면 처음부터).
## 항목 하나를 따로 바꾸면 '사용자 지정'.
class_name Gfx
extends RefCounted

const LEVELS := ["low", "mid", "high"]
const LEVEL_NAMES := {"auto": Copy.Q_AUTO, "low": Copy.Q_LOW, "mid": Copy.Q_MID, "high": Copy.Q_HIGH, "custom": Copy.Q_CUSTOM}
const PRESETS := {
	"low": {"scale": 0.67, "shadows": "off", "aa": "off", "effects": "off", "fleet": "box"},
	"mid": {"scale": 0.85, "shadows": "low", "aa": "2x", "effects": "on", "fleet": "lite"},
	"high": {"scale": 1.0, "shadows": "high", "aa": "2x", "effects": "on", "fleet": "model"},
}
## [열쇠, 이름, 값들, 값 이름들]
const ITEMS := [
	["scale", Copy.GFX_SCALE, [0.5, 0.67, 0.85, 1.0], ["50 %", "67 %", "85 %", "100 %"]],
	["shadows", Copy.GFX_SHADOWS, ["off", "low", "high"], [Copy.OFF, Copy.Q_LOW, Copy.Q_HIGH]],
	["aa", Copy.GFX_AA, ["off", "2x", "4x"], [Copy.OFF, "2×", "4×"]],
	["effects", Copy.GFX_EFFECTS, ["off", "on"], [Copy.OFF, Copy.ON]],
	["fleet", Copy.GFX_FLEET, ["box", "lite", "model"], [Copy.FLEET_BOX, Copy.FLEET_LITE, Copy.FLEET_MODEL]],
]
const FPS_CAPS := [30, 60, 120, 0]           # 0 = 없음(수직 동기면 화면 주기)
const DOWN_MS := 17.5                         # 최근 2 s 평균 화면 간격이 이를 넘으면(60 fps를 못 지킴, 한 번 끊김에는 5 % 여유)
const DOWN_HOLD_S := 4.0                      # 그 상태가 이만큼 이어지면 한 단계 내림
const DEFAULTS := {"quality": "auto", "auto_level": "", "auto_gpu": "", "items": {}, "countdown": true, "auto_update": null,
	"fps_cap": 0, "vsync": true, "window": "window", "watch_trends": true}

static var data := {}
static var _loaded := false
static var override := {}                    # 실행 인자 --gfx(시험·측정): 저장하지 않음
static var _fwin: Array = []                 # [[µs, ms]]
static var _slow_since_us := -1
static var drops: Array = []                 # 자동으로 내린 기록 [{t, from, to, ms}]
static var changed_cb: Array = []            # Callable들: 적용할 때 부름(장면·관전 차)


static func path() -> String:
	var home := OS.get_environment("HOME")
	return home.path_join(".config/tenth/settings.json")


static func _writable() -> bool:
	if Prefs.memory_only:
		return false
	var app := (Engine.get_main_loop() as SceneTree).root.get_node_or_null("App")
	return not (app != null and bool(app.get("offscreen")))


static func ensure_loaded() -> void:
	if _loaded:
		return
	_loaded = true
	data = DEFAULTS.duplicate(true)
	if Prefs.memory_only:
		return
	if FileAccess.file_exists(path()):
		var d = JSON.parse_string(FileAccess.get_file_as_string(path()))
		if typeof(d) == TYPE_DICTIONARY:
			for k in d:
				data[k] = d[k]
	elif Prefs.get_value("countdown", null) != null:
		data["countdown"] = bool(Prefs.get_value("countdown", true))       # 예전 화면 상태 파일의 값 옮김


static func save() -> void:
	if not _writable():
		return
	DirAccess.make_dir_recursive_absolute(path().get_base_dir())
	var f := FileAccess.open(path() + ".tmp", FileAccess.WRITE)
	if f == null:
		return
	f.store_string(JSON.stringify(data, "  "))
	f.close()
	DirAccess.rename_absolute(path() + ".tmp", path())


static func get_value(key: String) -> Variant:
	ensure_loaded()
	return data.get(key, DEFAULTS.get(key))


static func set_value(key: String, v: Variant) -> void:
	ensure_loaded()
	data[key] = v
	save()


## 지금 쓰는 단계(자동이면 고른 단계, 사용자 지정이면 "custom")
static func level() -> String:
	ensure_loaded()
	var q := String(data.get("quality", "auto"))
	if q == "auto":
		var a := String(data.get("auto_level", ""))
		return a if a in LEVELS else "high"
	return q


## 항목 값: 실행 인자 > 사용자 지정 값 > 단계 묶음
static func item(key: String) -> Variant:
	ensure_loaded()
	if override.has(key):
		return override[key]
	var q := String(data.get("quality", "auto"))
	if q == "custom":
		var it: Dictionary = data.get("items", {})
		if it.has(key):
			return it[key]
	var lv := level()
	return PRESETS.get(lv if lv in LEVELS else "high", PRESETS.high)[key]


## 단계 고르기(자동·낮음·중간·높음): 사용자 지정 값은 지운다
static func set_quality(q: String) -> void:
	ensure_loaded()
	data["quality"] = q
	data["items"] = {}
	if q == "auto":
		data["auto_level"] = ""                  # 다시 고름(GPU 이름으로)
		auto_pick(RenderingServer.get_video_adapter_name())
	save()
	apply()


## 항목 하나 바꾸기 -> 사용자 지정(지금 값들에서 시작)
static func set_item(key: String, v: Variant) -> void:
	ensure_loaded()
	if String(data.get("quality", "auto")) != "custom":
		var cur := {}
		for it in ITEMS:
			cur[it[0]] = item(it[0])
		data["items"] = cur
		data["quality"] = "custom"
	(data["items"] as Dictionary)[key] = v
	save()
	apply()


## 자동: GPU 이름으로 단계(처음 켤 때·GPU가 바뀌었을 때). 잰 값(12-01): 5060 노트북·4070·4060 Ti는 높음에서 관전 1,535대도 60 fps
static func auto_pick(adapter: String) -> String:
	ensure_loaded()
	if String(data.get("quality", "auto")) != "auto":
		return level()
	if String(data.get("auto_gpu", "")) == adapter and String(data.get("auto_level", "")) in LEVELS:
		return String(data.auto_level)
	var a := adapter.to_lower()
	var lv := "high"
	var weak := ["mx", "intel", "uhd", "iris", "llvmpipe", "vega", "radeon(tm)", "radeon graphics", "gt 1030", "gt 7", "mali",
		"adreno", "apple m1", "swiftshader"]
	var midish := ["gtx 9", "gtx 10", "gtx 16", "rtx 2050", "rtx 3050", "rx 5", "rx 6400", "rx 6500"]
	for w in weak:
		if a.contains(w):
			lv = "low"
	if lv == "high":
		for w in midish:
			if a.contains(w):
				lv = "mid"
	data["auto_gpu"] = adapter
	data["auto_level"] = lv
	save()
	return lv


## 주행·관전 중 화면 간격을 넣는다(main.gd가 그 화면일 때만). 자동이고 60 fps를 계속 못 지키면 한 단계 내리고 참을 돌려줌
static func watch_frame(now_us: int, dt_ms: float) -> bool:
	ensure_loaded()
	if String(data.get("quality", "auto")) != "auto" or not override.is_empty():
		_fwin.clear()
		return false
	_fwin.append([now_us, dt_ms])
	while not _fwin.is_empty() and now_us - int(_fwin[0][0]) > 2000000:
		_fwin.pop_front()
	if _fwin.size() < 30 or now_us - int(_fwin[0][0]) < 1500000:
		return false
	var m := 0.0
	for it in _fwin:
		m += float(it[1])
	m /= _fwin.size()
	if m <= DOWN_MS:
		_slow_since_us = -1
		return false
	if _slow_since_us < 0:
		_slow_since_us = now_us
		return false
	if now_us - _slow_since_us < int(DOWN_HOLD_S * 1e6):
		return false
	var lv := level()
	var i := LEVELS.find(lv)
	_slow_since_us = -1
	_fwin.clear()
	if i <= 0:
		return false
	data["auto_level"] = LEVELS[i - 1]
	drops.append({"t": snappedf(Time.get_ticks_msec() / 1000.0, 0.1), "from": lv, "to": LEVELS[i - 1], "ms": snappedf(m, 0.1)})
	print("TENTH_GFX_DROP ", JSON.stringify(drops[-1]))
	save()
	apply()
	return true


## 지금 값을 화면에 적용: 루트 뷰포트(렌더 배율·안티에일리어싱), 수직 동기·프레임 상한·창 모드, 그리고 등록된 콜백(장면 효과·그림자·관전 차)
static func apply() -> void:
	ensure_loaded()
	var tree := Engine.get_main_loop() as SceneTree
	if tree == null:
		return
	var vp := tree.root
	var sc := float(item("scale"))
	vp.scaling_3d_mode = Viewport.SCALING_3D_MODE_FSR if sc < 0.999 else Viewport.SCALING_3D_MODE_BILINEAR
	vp.scaling_3d_scale = sc
	vp.msaa_3d = {"off": Viewport.MSAA_DISABLED, "2x": Viewport.MSAA_2X, "4x": Viewport.MSAA_4X}.get(String(item("aa")), Viewport.MSAA_2X)
	var sh := String(item("shadows"))
	RenderingServer.directional_shadow_atlas_set_size(2048 if sh == "low" else 4096, true)
	var app := tree.root.get_node_or_null("App")
	var captured := app != null and bool(app.get("offscreen"))
	if not captured:                              # 화면 밖 캡처(시험·측정)는 창·동기를 건드리지 않음
		DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_ENABLED if bool(get_value("vsync")) else DisplayServer.VSYNC_DISABLED)
		Engine.max_fps = int(get_value("fps_cap"))
		var full := String(get_value("window")) == "fullscreen"
		var want := DisplayServer.WINDOW_MODE_FULLSCREEN if full else DisplayServer.WINDOW_MODE_WINDOWED
		if DisplayServer.window_get_mode() != want and not (not full and DisplayServer.window_get_mode() == DisplayServer.WINDOW_MODE_MAXIMIZED):
			DisplayServer.window_set_mode(want)
	for cb in changed_cb:
		if (cb as Callable).is_valid():
			(cb as Callable).call()


## 장면(world.gd)이 화면 효과·그림자를 켤 때 품질이 허락하는 만큼만(위에서 보기 등 장면이 끈 것은 그대로 끔)
static func limit_scene(env: Environment, sun: DirectionalLight3D) -> void:
	if String(item("effects")) == "off":
		env.ssr_enabled = false
		env.ssao_enabled = false
		env.glow_enabled = false
	if String(item("shadows")) == "off":
		sun.shadow_enabled = false


## 자동 업데이트(실행기가 시작할 때 settings.json에서 읽음): 정한 적이 없으면 실행기 기본(config.yaml auto_update, 없으면 켬 --
## 허브 PC = ~/.config/tenth/hub.yaml이 있는 PC는 끔)
static func auto_update_on() -> bool:
	var v: Variant = get_value("auto_update")
	if v != null:
		return bool(v)
	var home := OS.get_environment("HOME")
	var cfg := home.path_join(".config/tenth/config.yaml")
	if FileAccess.file_exists(cfg):
		for line in FileAccess.get_file_as_string(cfg).split("\n"):
			if line.begins_with("auto_update:"):
				var t := line.substr(12).split("#")[0].strip_edges().to_lower()
				if t != "":
					return not (t in ["false", "0", "no", "off"])
	return not FileAccess.file_exists(home.path_join(".config/tenth/hub.yaml"))


## 설정 줄에 보일 품질 값: 자동이면 "자동 · 중간"
static func quality_text() -> String:
	ensure_loaded()
	var q := String(data.get("quality", "auto"))
	if q == "auto":
		return Copy.Q_AUTO_AS % String(LEVEL_NAMES.get(level(), ""))
	return String(LEVEL_NAMES.get(q, q))


static func item_text(key: String) -> String:
	for it in ITEMS:
		if it[0] == key:
			var i: int = (it[2] as Array).find(item(key))
			return String(it[3][i]) if i >= 0 else str(item(key))
	return str(item(key))


## 값 하나 앞뒤로(d = ±1)
static func step_item(key: String, d: int) -> void:
	for it in ITEMS:
		if it[0] == key:
			var vals: Array = it[2]
			var i := vals.find(item(key))
			set_item(key, vals[clampi(i + d, 0, vals.size() - 1)] if i >= 0 else vals[-1])
			return


static func step_quality(d: int) -> void:
	var order := ["auto", "low", "mid", "high"]
	var q := String(get_value("quality"))
	var i := order.find(q)
	if i < 0:
		i = 0                                       # 사용자 지정 -> 자동부터
	set_quality(order[clampi(i + d, 0, order.size() - 1)])
