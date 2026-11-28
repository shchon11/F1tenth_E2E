// 홀 벽: 짙은 회색 판(1.2 m 폭 세로 이음매) + 아래 1 m 걸레받이 띠. 색 없음.
shader_type spatial;

varying vec3 wp;

void vertex() {
	wp = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	float along = wp.x + wp.z;
	float seam = 1.0 - smoothstep(0.0, 0.015, abs(fract(along / 1.2) - 0.5) * 1.2 - 0.585);
	float base = step(wp.y, 1.0);
	vec3 c = vec3(0.075, 0.08, 0.085);
	c = mix(c, vec3(0.05, 0.053, 0.056), seam * 0.8);
	c = mix(c, vec3(0.11, 0.115, 0.12), base * 0.6);
	ALBEDO = c;
	ROUGHNESS = 0.85;
	SPECULAR = 0.3;
}
