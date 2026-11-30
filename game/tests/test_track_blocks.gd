extends TestCase
## 코스의 블록(12-01): 서버 blocks {x, y, w, d, yaw}를 그 크기·방향의 상자로(덕트 아님). 호스 편집 중엔 숨김(호스 문서가 그 둘레를 그림).

const TV := preload("res://scripts/race/track_view.gd")


func test_blocks_drawn_as_boxes() -> void:
	var tv := Node3D.new()
	tv.set_script(load("res://scripts/race/track_view.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(tv)
	var blocks := [{"x": 2.0, "y": 3.0, "w": 0.4, "d": 0.3, "yaw": 0.5}, {"x": 5.0, "y": 3.0, "w": 0.35, "d": 0.3, "yaw": 0.0}]
	tv.build({"hoses": [], "walls_poly": [], "lane": {}, "bounds": [0, 0, 10, 10], "sectors": [], "blocks": blocks})
	var mi := tv.get_node_or_null("blocks") as MultiMeshInstance3D
	check(mi != null and mi.multimesh.instance_count == 2, "블록 둘 = 상자 둘")
	# (머리 없는 시험 실행기의 렌더러는 MultiMesh의 놓임을 돌려주지 않아, 놓임은 그것을 만드는 함수로 본다)
	var x: Transform3D = TV.block_xform(blocks[0])
	check(x.origin.is_equal_approx(Vector3(2.0, 0.5 * TV.BLOCK_H, -3.0)), "자리: 시뮬 (x, y) -> (x, 높이/2, -y): %s" % x.origin)
	check(is_equal_approx(x.basis.x.length(), 0.4) and is_equal_approx(x.basis.z.length(), 0.3), "크기 w × d")
	var ax := x.basis.x.normalized()
	check(is_equal_approx(atan2(-ax.z, ax.x), 0.5), "긴 변 방향 = yaw(시뮬 반시계)")
	tv.show_server_hoses(false)
	check(not mi.visible, "호스 편집 중엔 숨김")
	tv.show_server_hoses(true)
	check(mi.visible, "다시 보임")
	tv.build({"hoses": [], "walls_poly": [], "lane": {}, "bounds": [0, 0, 10, 10], "sectors": []})
	check(tv.get_node_or_null("blocks") == null, "블록 없는 코스")
	tv.free()
