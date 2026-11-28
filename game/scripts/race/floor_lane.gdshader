// 홀 바닥(대회장의 칠한 콘크리트 바닥): 어두운 회색 + 낮은 주파수 얼룩 + 고운 알갱이, 은은한 반사(거칠기 0.32~0.5).
// 달릴 수 있는 면(서버가 보낸 차로 마스크)은 한 단 밝게. 격자는 위에서 보는 화면(편집·바퀴 기록)에서만(grid_amount).
shader_type spatial;
render_mode cull_disabled;

uniform vec4 base_color : source_color = vec4(0.075, 0.082, 0.086, 1.0);
uniform vec4 lane_color : source_color = vec4(0.115, 0.124, 0.13, 1.0);
uniform vec4 line_color : source_color = vec4(0.15, 0.16, 0.165, 1.0);
uniform sampler2D lane_mask : filter_linear, repeat_disable;
uniform vec2 mask_origin = vec2(0.0);   // 시뮬 (x, y)
uniform vec2 mask_size = vec2(1.0);     // [m]
uniform float has_mask = 0.0;
uniform float grid_amount = 0.0;        // 0 = 격자 없음(주행), 0.6 = 위에서 보는 화면
uniform float grain_amount = 1.0;       // 알갱이 세기(진단·위에서 보는 화면)

varying vec3 world_pos;

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

float hash(vec2 p) {
	p = fract(p * vec2(123.34, 456.21));
	p += dot(p, p + 45.32);
	return fract(p.x * p.y);
}

float vnoise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}

float fbm(vec2 p) {
	float v = 0.0;
	float a = 0.5;
	for (int k = 0; k < 4; k++) {
		v += a * vnoise(p);
		p *= 2.03;
		a *= 0.5;
	}
	return v;
}

float grid(vec2 p, float pitch, float width) {
	vec2 g = abs(fract(p / pitch - 0.5) - 0.5) * pitch;
	vec2 fw = fwidth(p);
	vec2 l = 1.0 - smoothstep(vec2(width) - fw, vec2(width) + fw, g);
	return max(l.x, l.y);
}

void fragment() {
	vec2 sim = vec2(world_pos.x, -world_pos.z);
	vec2 uv = (sim - mask_origin) / mask_size;
	float inside = step(0.0, uv.x) * step(uv.x, 1.0) * step(0.0, uv.y) * step(uv.y, 1.0);
	float lane = has_mask * inside * texture(lane_mask, clamp(uv, vec2(0.0), vec2(1.0))).r;
	vec3 c = mix(base_color.rgb, lane_color.rgb, lane);
	// 얼룩(2~6 m)과 알갱이(1 cm): 화면에서 멀어지면 알갱이는 사라진다
	float blotch = fbm(sim * 0.35);
	float fine = hash(floor(sim * 90.0));
	float fw = length(fwidth(sim));
	float grain_fade = clamp(1.0 - fw * 40.0, 0.0, 1.0);
	// 위에서 보는 화면(격자 켬)에서는 무광: 바로 위 해 빛이 거칠기 얼룩을 큰 반짝임으로 비추지 않게
	float matte = step(0.01, grid_amount);
	c *= 0.90 + 0.16 * blotch * (1.0 - matte);
	c *= 1.0 + (fine - 0.5) * 0.10 * grain_fade * grain_amount;
	c = mix(c, line_color.rgb, grid(sim, 1.0, 0.004) * grid_amount);
	ALBEDO = c;
	ROUGHNESS = mix(mix(0.50, 0.32, blotch), 0.95, matte);
	SPECULAR = mix(0.42, 0.08, matte);
}
