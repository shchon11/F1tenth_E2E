extends TestCase
## 화면 문구 한 곳(Copy, 12-01): 화면 스크립트에 한글 글자를 직접 쓰지 않는다(문구 표 COPY.md의 키 = Copy 상수, 1:1).
## 밖에 둔 것: copy.gd 자신, 앱에서 안 보이는 개발용 장면(race_hud.gd · keys.gd), 로그만 쓰는 MsgPack 오류, 학습 기록 첫 줄의
## 머리("질문:")를 떼는 자료 형식.

const SKIP := ["res://scripts/ui/copy.gd", "res://scripts/ui/race_hud.gd", "res://scripts/ui/keys.gd", "res://scripts/net/msgpack.gd"]
const DATA_WORDS := ["질문:"]


func _gd_files(dir: String, out: Array) -> void:
	for f in DirAccess.get_files_at(dir):
		if f.ends_with(".gd"):
			out.append(dir.path_join(f))
	for d in DirAccess.get_directories_at(dir):
		_gd_files(dir.path_join(d), out)


## 한 줄의 코드 부분(주석 밖)에 있는 큰따옴표 문자열들
static func _strings(line: String) -> Array:
	var out: Array = []
	var q := ""
	var cur := ""
	var i := 0
	while i < line.length():
		var c := line[i]
		if q != "":
			if c == "\\":
				cur += line.substr(i, 2)
				i += 2
				continue
			if c == q:
				if q == "\"":
					out.append(cur)
				q = ""
				cur = ""
			else:
				cur += c
		elif c == "\"" or c == "'":
			q = c
		elif c == "#":
			break
		i += 1
	return out


static func _hangul(s: String) -> bool:
	for k in s.length():
		var u := s.unicode_at(k)
		if u >= 0xAC00 and u <= 0xD7A3:
			return true
	return false


func test_screen_scripts_read_copy() -> void:
	var files: Array = []
	_gd_files("res://scripts", files)
	var bad: Array = []
	for p in files:
		if p in SKIP:
			continue
		var lines := FileAccess.get_file_as_string(p).split("\n")
		for n in lines.size():
			var line: String = lines[n]
			if line.contains("push_error(") or line.contains("push_warning(") or line.contains("print("):
				continue
			for s in _strings(line):
				if _hangul(s) and not (s in DATA_WORDS):
					bad.append("%s:%d %s" % [p.get_file(), n + 1, s])
	check(files.size() > 20, "스크립트를 읽음: %d" % files.size())
	eq(bad, [], "화면 글자는 Copy에서")


func test_scene_texts_come_from_copy() -> void:
	var m: Control = (load("res://scenes/screens/main_menu.tscn") as PackedScene).instantiate()
	(Engine.get_main_loop() as SceneTree).root.add_child(m)
	eq((m.get_node("%Run") as Button).text, Copy.MAIN_DRIVE, "메인 첫 단추")
	eq((m.get_node("%Quit") as Button).text, Copy.MAIN_QUIT, "메인 종료")
	check((m.get_node("Sub") as HBoxContainer).get_theme_constant("separation") >= 40, "설정·종료가 한 줄 글처럼 붙지 않음(낱말 줄 간격)")
	m.queue_free()
	var s: Control = (load("res://scenes/screens/setup.tscn") as PackedScene).instantiate()
	(Engine.get_main_loop() as SceneTree).root.add_child(s)
	eq((s.get_node("Title") as Label).text, Copy.SETUP_TITLE, "주행 준비 제목")
	eq((s.get_node("%Back") as Button).text, Copy.BACK, "뒤로")
	s.queue_free()


func test_aliases_follow_common() -> void:
	eq(Copy.HUD_BEST, Copy.BEST_LAP, "화면 상수는 공통 말을 가리킴(바꾸려면 그 화면 상수만)")
	eq(Copy.SETUP_LAPS_N % 10, "10랩", "랩 수 형식")
	eq(Copy.TRAIN_LEFT % "3분", "3분 남음", "남은 시간 어순")
