## 실내 경기장: 코스를 둘러싼 어두운 홀(벽·천장·천장 조명 줄). 색은 없다(A안): 벽은 짙은 회색, 조명은 흰빛.
## 코스 크기에 맞춰 build(bounds)로 다시 짓는다. 천장 조명 줄은 빛을 내는 얇은 판(글로우가 은은하게 번짐) + 위에서
## 내리비추는 넓은 빛 몇 개(그림자는 해 빛 하나만 만든다: 성능).
extends Node3D

const HEIGHT := 7.0
const MARGIN := 9.0


func build(bounds: Rect2) -> void:
	for ch in get_children():
		ch.queue_free()
	var r := bounds.grow(MARGIN)
	var c := r.get_center()
	var panel := ShaderMaterial.new()
	panel.shader = load("res://scripts/race/hall_wall.gdshader")
	# 벽 넷
	for side in 4:
		var mi := MeshInstance3D.new()
		var bm := BoxMesh.new()
		var horiz := side < 2
		var length := r.size.x if horiz else r.size.y
		bm.size = Vector3(length + 0.4, HEIGHT, 0.2)
		mi.mesh = bm
		mi.material_override = panel
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		var pos := Vector2.ZERO
		var yaw := 0.0
		match side:
			0: pos = Vector2(c.x, r.position.y)
			1: pos = Vector2(c.x, r.end.y)
			2:
				pos = Vector2(r.position.x, c.y)
				yaw = PI / 2.0
			3:
				pos = Vector2(r.end.x, c.y)
				yaw = PI / 2.0
		mi.transform = Transform3D(Basis(Vector3.UP, yaw), Geo.to_godot(pos.x, pos.y, HEIGHT * 0.5))
		add_child(mi)
	# 천장
	var roof := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = r.size
	pm.flip_faces = true
	roof.mesh = pm
	var cm := StandardMaterial3D.new()
	cm.albedo_color = Color(0.03, 0.032, 0.035)
	cm.roughness = 1.0
	roof.material_override = cm
	roof.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	roof.position = Geo.to_godot(c.x, c.y, HEIGHT)
	add_child(roof)
	# 천장 조명 줄: 비스듬한 줄 여러 개(목업의 사선 조명)
	var lm := StandardMaterial3D.new()
	lm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	lm.albedo_color = Color(0.95, 0.95, 0.93)
	lm.emission_enabled = true
	lm.emission = Color(1, 1, 1)
	lm.emission_energy_multiplier = 1.6
	var n := int(ceil(r.size.x / 3.2))
	for i in n:
		var x := r.position.x + (float(i) + 0.5) * r.size.x / float(n)
		var seg := r.size.y / 4.0
		for j in 4:
			var y := r.position.y + (float(j) + 0.5) * seg
			var strip := MeshInstance3D.new()
			var sb := BoxMesh.new()
			sb.size = Vector3(0.12, 0.04, seg * 0.6)
			strip.mesh = sb
			strip.material_override = lm
			strip.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			strip.transform = Transform3D(Basis(Vector3.UP, 0.35), Geo.to_godot(x, y, HEIGHT - 0.05))
			add_child(strip)
	# 내리비추는 넓은 빛(그림자 없음): 코스 위를 고르게
	var k := 3
	for i in k:
		for j in k:
			var o := OmniLight3D.new()
			var px := r.position.x + MARGIN + (float(i) + 0.5) * (r.size.x - 2 * MARGIN) / float(k)
			var py := r.position.y + MARGIN + (float(j) + 0.5) * (r.size.y - 2 * MARGIN) / float(k)
			o.position = Geo.to_godot(px, py, HEIGHT - 1.0)
			o.omni_range = maxf(r.size.x, r.size.y) * 0.55
			o.omni_attenuation = 1.2
			o.light_energy = 0.55
			o.light_color = Color(0.96, 0.97, 1.0)
			o.shadow_enabled = false
			add_child(o)
