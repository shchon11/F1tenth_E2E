extends TestCase
## 자동 갱신 한 줄(실행기 --update-note): 메인 화면 오른쪽 아래 구석에 값만, 없으면 숨김.


func _menu() -> Control:
	var inst: Control = (load("res://scenes/screens/main_menu.tscn") as PackedScene).instantiate()
	(Engine.get_main_loop() as SceneTree).root.add_child(inst)
	return inst


func test_note_from_launcher_arg() -> void:
	var args := App.parse_args(PackedStringArray(["--server=127.0.0.1:47800", "--update-note=새 판 확인 못 함"]))
	eq(String(args.get("update-note", "")), "새 판 확인 못 함", "실행기 인자")


func test_note_corner_line() -> void:
	var m := _menu()
	var note: Label = m.get_node("%Note")
	check(not note.visible, "갱신 한 줄이 없으면 숨김")
	m.set_note("새 판 확인 못 함")
	check(note.visible and note.text == "새 판 확인 못 함", "한 줄이 보임: %s" % note.text)
	check(note.position.x >= 960.0 and note.position.y >= 1100.0, "오른쪽 아래 구석: %s" % note.position)
	eq(note.horizontal_alignment, HORIZONTAL_ALIGNMENT_RIGHT, "오른쪽 맞춤")
	m.set_note("")
	check(not note.visible, "지우면 숨김")
	m.queue_free()
