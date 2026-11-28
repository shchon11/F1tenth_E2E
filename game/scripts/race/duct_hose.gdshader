// 덕트 호스: 둥근 관 + 주름(관 길이 방향으로 반복되는 골). UV.x = 관을 따라 잰 거리[m], TANGENT = 관 방향.
// 주름 간격·깊이는 실물 알루미늄 덕트 호스 정도(약 3.5 cm). 마루는 넓고 골은 좁게(사인 대신 둥근 마루), 골에는 은은한
// 가림(AO)과 덜 반짝임. 멀리서는 줄무늬가 깜빡이지 않게 화면 크기로 흐리게 한다.
shader_type spatial;
render_mode cull_disabled;

uniform vec4 base_color : source_color = vec4(0.62, 0.64, 0.66, 1.0);
uniform float period = 0.035;
uniform float depth = 0.32;

void fragment() {
	float u = UV.x / period;
	float fw = fwidth(u);
	float fade = clamp(1.6 - fw * 3.0, 0.0, 1.0);
	float ph = fract(u);
	// 둥근 마루: 0..1 한 주기 안에서 가운데가 높고 끝(골)이 좁게 파임
	float x = ph * 2.0 - 1.0;
	float crest = 1.0 - x * x;                          // 0(골) ~ 1(마루)
	float slope = -2.0 * x;                              // d crest / d x
	NORMAL = normalize(NORMAL + TANGENT * slope * depth * 0.5 * fade);
	float groove = smoothstep(0.0, 0.35, crest);
	float shade = mix(1.0, 0.80 + 0.20 * groove, fade);
	ALBEDO = base_color.rgb * shade;
	AO = mix(1.0, 0.65 + 0.35 * groove, fade);
	AO_LIGHT_AFFECT = 0.5;
	ROUGHNESS = mix(0.58, 0.40, groove * fade);
	METALLIC = 0.30;
	SPECULAR = 0.5;
}
