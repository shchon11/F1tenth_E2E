## 사람의 화면 선택(시점, 표시 층)을 저장해 다음 실행에도 유지한다. 파일 하나: user://prefs.json.
## 서버 자료가 아니라 이 앱의 화면 상태라 앱이 직접 쓴다(구조 설계서 §2.1 "앱은 화면 상태만").
## 시험·캡처(--offscreen)는 사람의 파일을 건드리지 않게 따로 둔다(user://prefs_offscreen.json).
class_name Prefs
extends RefCounted

static var _data: Dictionary = {}
static var _loaded := false
## 시험 실행기가 켠다: 파일을 읽지도 쓰지도 않는다(사람의 선택이 시험 결과를 바꾸지 않게)
static var memory_only := false


static func _path() -> String:
	var app := (Engine.get_main_loop() as SceneTree).root.get_node_or_null("App")
	if app != null and bool(app.get("offscreen")):
		return "user://prefs_offscreen.json"
	return "user://prefs.json"


static func _load() -> void:
	if _loaded:
		return
	_loaded = true
	if memory_only:
		return
	if FileAccess.file_exists(_path()):
		var d = JSON.parse_string(FileAccess.get_file_as_string(_path()))
		if typeof(d) == TYPE_DICTIONARY:
			_data = d


static func get_value(key: String, default: Variant = null) -> Variant:
	_load()
	return _data.get(key, default)


static func set_value(key: String, value: Variant) -> void:
	_load()
	_data[key] = value
	if memory_only:
		return
	var f := FileAccess.open(_path(), FileAccess.WRITE)
	if f != null:
		f.store_string(JSON.stringify(_data, " "))
		f.close()
