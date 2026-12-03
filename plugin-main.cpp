#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/image-file.h>
#include <graphics/vec4.h>
#include <util/platform.h>
#include <plugin-support.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <random>
#include <string>

OBS_DECLARE_MODULE()

namespace {

const float kPi = 3.14159265f;
std::mt19937 g_rng{std::random_device{}()};

float rnd(float a, float b)
{
	return std::uniform_real_distribution<float>(a, b)(g_rng);
}

struct V3 {
	float x, y, z;
};

struct TexInfo {
	float w, h, k;
};

struct Avatar {
	obs_source_t *self = nullptr;
	obs_source_t *audio_src = nullptr;
	std::string audio_name;
	std::string skin_path;

	gs_image_file_t img;
	bool img_loaded = false;
	gs_texrender_t *render = nullptr;
	gs_samplerstate_t *sampler = nullptr;
	float tone[3] = {0.8f, 0.6f, 0.5f};
	bool detected_slim = false;

	uint32_t width = 800;
	uint32_t height = 1000;
	float thr_db = -45.f;
	float range_db = 20.f;
	float cam_yaw = 20.f;
	float cam_pitch = 15.f;
	float cam_zoom = 1.f;
	int arm_mode = 0;
	int eye_type = 0;
	int eye_row = 4;
	int eye_inset = 1;
	int eye_w = 2;
	int eye_h = 2;
	bool guides = false;
	float mouth_h = 1.5f;
	uint32_t eye_color = 0xFF181818;
	uint32_t blink_color = 0xFF181818;
	bool sitting = false;
	float sit = 0.f;
	bool blink_on = true;
	float blink_min = 2.f;
	float blink_max = 6.f;
	float blink_ms = 140.f;
	float double_chance = 15.f;
	bool mouth_on = true;
	float mouth_w = 4.f;
	int mouth_row = 6;
	int mouth_open_mode = 1;
	float mouth_offset = 0.5f;
	uint32_t mouth_color = 0xFF101028;
	float sway = 1.f;
	float bounce = 1.f;

	std::atomic<float> rms{0.f};
	std::atomic<uint64_t> rms_time{0};
	float open = 0.f;
	float t = 0.f;
	float blink_left = 0.f;
	float next_blink = 3.f;
	float double_gap = 0.f;
	bool double_pending = false;
	float retry = 0.f;

	obs_hotkey_id hk_blink = OBS_INVALID_HOTKEY_ID;
	obs_hotkey_id hk_eyes = OBS_INVALID_HOTKEY_ID;
	obs_hotkey_id hk_sit = OBS_INVALID_HOTKEY_ID;
};

const int kEyeTypeCount = 7;

void audio_cb(void *param, obs_source_t *, const struct audio_data *audio, bool muted)
{
	Avatar *a = static_cast<Avatar *>(param);
	float level = 0.f;
	if (!muted && audio->frames && audio->data[0]) {
		const float *d = reinterpret_cast<const float *>(audio->data[0]);
		double sum = 0.0;
		for (uint32_t i = 0; i < audio->frames; i++)
			sum += (double)d[i] * d[i];
		level = (float)std::sqrt(sum / audio->frames);
	}
	a->rms.store(level);
	a->rms_time.store(os_gettime_ns());
}

void detach_audio(Avatar *a)
{
	if (a->audio_src) {
		obs_source_remove_audio_capture_callback(a->audio_src, audio_cb, a);
		obs_source_release(a->audio_src);
		a->audio_src = nullptr;
	}
	a->rms.store(0.f);
}

void attach_audio(Avatar *a)
{
	detach_audio(a);
	if (a->audio_name.empty())
		return;
	a->audio_src = obs_get_source_by_name(a->audio_name.c_str());
	if (a->audio_src)
		obs_source_add_audio_capture_callback(a->audio_src, audio_cb, a);
}

void load_skin(Avatar *a)
{
	obs_enter_graphics();
	if (a->img_loaded) {
		gs_image_file_free(&a->img);
		a->img_loaded = false;
	}
	obs_leave_graphics();

	if (a->skin_path.empty())
		return;

	gs_image_file_init(&a->img, a->skin_path.c_str());
	a->img_loaded = true;
	if (!a->img.loaded)
		return;

	const uint8_t *px = a->img.texture_data;
	uint32_t w = a->img.cx;
	uint32_t h = a->img.cy;
	bool bgr = a->img.format == GS_BGRA || a->img.format == GS_BGRX;
	bool fmt_ok = bgr || a->img.format == GS_RGBA;
	a->detected_slim = false;
	if (px && fmt_ok && w >= 64) {
		float k = w / 64.f;
		auto at = [&](float ux, float uy) -> const uint8_t * {
			uint32_t x = (uint32_t)(ux * k);
			uint32_t y = (uint32_t)(uy * k);
			if (x >= w || y >= h)
				x = y = 0;
			return px + ((size_t)y * w + x) * 4;
		};
		const uint8_t *p = at(8.f, 13.f);
		a->tone[0] = (bgr ? p[2] : p[0]) / 255.f;
		a->tone[1] = p[1] / 255.f;
		a->tone[2] = (bgr ? p[0] : p[2]) / 255.f;
		if (h >= w && a->img.format != GS_BGRX)
			a->detected_slim = at(55.f, 25.f)[3] == 0;
	}

	obs_enter_graphics();
	gs_image_file_init_texture(&a->img);
	obs_leave_graphics();
}

void start_blink(Avatar *a, bool allow_double)
{
	a->blink_left = a->blink_ms / 1000.f;
	a->double_pending = allow_double && rnd(0.f, 100.f) < a->double_chance;
}

vec4 color_from(uint32_t c)
{
	vec4 v;
	vec4_set(&v, (c & 0xFF) / 255.f, ((c >> 8) & 0xFF) / 255.f, ((c >> 16) & 0xFF) / 255.f, 1.f);
	return v;
}

void tri_vert(const V3 &p, float u, float v)
{
	gs_texcoord(u, v, 0);
	gs_vertex3f(p.x, p.y, p.z);
}

void emit_quad(V3 a, V3 b, V3 c, V3 d, float u0, float v0, float u1, float v1)
{
	tri_vert(a, u0, v0);
	tri_vert(b, u1, v0);
	tri_vert(c, u1, v1);
	tri_vert(a, u0, v0);
	tri_vert(c, u1, v1);
	tri_vert(d, u0, v1);
}

void emit_box(const TexInfo &t, float ux, float uy, float w, float h, float d, V3 c, float inf, bool mirror)
{
	float hx = w / 2 + inf, hy = h / 2 + inf, hz = d / 2 + inf;
	float x0 = c.x - hx, x1 = c.x + hx;
	float y0 = c.y - hy, y1 = c.y + hy;
	float z0 = c.z - hz, z1 = c.z + hz;

	auto face = [&](V3 a, V3 b, V3 cc, V3 dd, float px, float py, float pw, float ph) {
		float u0 = px * t.k / t.w, u1 = (px + pw) * t.k / t.w;
		float v0 = py * t.k / t.h, v1 = (py + ph) * t.k / t.h;
		if (mirror)
			std::swap(u0, u1);
		emit_quad(a, b, cc, dd, u0, v0, u1, v1);
	};

	face({x0, y1, z1}, {x1, y1, z1}, {x1, y0, z1}, {x0, y0, z1}, ux + d, uy + d, w, h);
	face({x1, y1, z0}, {x0, y1, z0}, {x0, y0, z0}, {x1, y0, z0}, ux + d + w + d, uy + d, w, h);
	face({x0, y1, z0}, {x1, y1, z0}, {x1, y1, z1}, {x0, y1, z1}, ux + d, uy, w, d);
	face({x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, ux + d + w, uy, w, d);
	float rx = mirror ? ux + d + w : ux;
	float lx = mirror ? ux : ux + d + w;
	face({x0, y1, z0}, {x0, y1, z1}, {x0, y0, z1}, {x0, y0, z0}, rx, uy + d, d, h);
	face({x1, y1, z1}, {x1, y1, z0}, {x1, y0, z0}, {x1, y0, z1}, lx, uy + d, d, h);
}

void solid_rect(gs_eparam_t *cp, const vec4 &col, float x0, float yt, float x1, float yb, float z)
{
	gs_effect_set_vec4(cp, &col);
	gs_effect_update_params(gs_get_effect());
	gs_render_start(true);
	gs_vertex3f(x0, yt, z);
	gs_vertex3f(x1, yt, z);
	gs_vertex3f(x1, yb, z);
	gs_vertex3f(x0, yt, z);
	gs_vertex3f(x1, yb, z);
	gs_vertex3f(x0, yb, z);
	gs_vertbuffer_t *vb = gs_render_save();
	gs_load_vertexbuffer(vb);
	gs_draw(GS_TRIS, 0, 0);
	gs_vertexbuffer_destroy(vb);
}

const char *sa_name(void *)
{
	return "Minecraft Skin Avatar (3D)";
}

void sa_update(void *data, obs_data_t *s)
{
	Avatar *a = static_cast<Avatar *>(data);

	std::string path = obs_data_get_string(s, "skin_path");
	if (path != a->skin_path || !a->img_loaded) {
		a->skin_path = path;
		load_skin(a);
	}

	std::string audio = obs_data_get_string(s, "audio_source");
	if (audio != a->audio_name || (!a->audio_src && !audio.empty())) {
		a->audio_name = audio;
		attach_audio(a);
	}

	a->width = (uint32_t)obs_data_get_int(s, "width");
	a->height = (uint32_t)obs_data_get_int(s, "height");
	a->thr_db = (float)obs_data_get_double(s, "threshold_db");
	a->range_db = (float)obs_data_get_double(s, "range_db");
	a->cam_yaw = (float)obs_data_get_double(s, "cam_yaw");
	a->cam_pitch = (float)obs_data_get_double(s, "cam_pitch");
	a->cam_zoom = (float)obs_data_get_double(s, "cam_zoom");
	a->arm_mode = (int)obs_data_get_int(s, "arm_mode");
	a->eye_type = (int)obs_data_get_int(s, "eye_type");
	a->eye_color = (uint32_t)obs_data_get_int(s, "eye_color");
	a->blink_color = (uint32_t)obs_data_get_int(s, "blink_color");
	a->sitting = obs_data_get_bool(s, "sitting");
	a->eye_row = (int)obs_data_get_int(s, "eye_row");
	a->eye_inset = (int)obs_data_get_int(s, "eye_inset");
	a->eye_w = (int)obs_data_get_int(s, "eye_w");
	a->eye_h = (int)obs_data_get_int(s, "eye_h");
	a->guides = obs_data_get_bool(s, "guides");
	a->mouth_h = (float)obs_data_get_double(s, "mouth_h");
	a->blink_on = obs_data_get_bool(s, "blink_on");
	a->blink_min = (float)obs_data_get_double(s, "blink_min");
	a->blink_max = std::max(a->blink_min, (float)obs_data_get_double(s, "blink_max"));
	a->blink_ms = (float)obs_data_get_double(s, "blink_ms");
	a->double_chance = (float)obs_data_get_double(s, "double_chance");
	a->mouth_on = obs_data_get_bool(s, "mouth_on");
	a->mouth_w = (float)obs_data_get_double(s, "mouth_w");
	a->mouth_row = (int)obs_data_get_int(s, "mouth_row");
	a->mouth_open_mode = (int)obs_data_get_int(s, "mouth_open_mode");
	a->mouth_offset = (float)obs_data_get_double(s, "mouth_offset");
	a->mouth_color = (uint32_t)obs_data_get_int(s, "mouth_color");
	a->sway = (float)obs_data_get_double(s, "sway");
	a->bounce = (float)obs_data_get_double(s, "bounce");
}

void sa_defaults(obs_data_t *s)
{
	obs_data_set_default_int(s, "width", 800);
	obs_data_set_default_int(s, "height", 1000);
	obs_data_set_default_double(s, "threshold_db", -45.0);
	obs_data_set_default_double(s, "range_db", 20.0);
	obs_data_set_default_double(s, "cam_yaw", 20.0);
	obs_data_set_default_double(s, "cam_pitch", 15.0);
	obs_data_set_default_double(s, "cam_zoom", 1.0);
	obs_data_set_default_int(s, "arm_mode", 0);
	obs_data_set_default_int(s, "eye_type", 0);
	obs_data_set_default_int(s, "eye_color", 0xFF181818);
	obs_data_set_default_int(s, "blink_color", 0xFF181818);
	obs_data_set_default_bool(s, "sitting", false);
	obs_data_set_default_int(s, "eye_row", 4);
	obs_data_set_default_int(s, "eye_inset", 1);
	obs_data_set_default_int(s, "eye_w", 2);
	obs_data_set_default_int(s, "eye_h", 2);
	obs_data_set_default_bool(s, "guides", false);
	obs_data_set_default_double(s, "mouth_h", 1.5);
	obs_data_set_default_bool(s, "blink_on", true);
	obs_data_set_default_double(s, "blink_min", 2.0);
	obs_data_set_default_double(s, "blink_max", 6.0);
	obs_data_set_default_double(s, "blink_ms", 140.0);
	obs_data_set_default_double(s, "double_chance", 15.0);
	obs_data_set_default_bool(s, "mouth_on", true);
	obs_data_set_default_double(s, "mouth_w", 4.0);
	obs_data_set_default_int(s, "mouth_row", 6);
	obs_data_set_default_int(s, "mouth_open_mode", 1);
	obs_data_set_default_double(s, "mouth_offset", 0.5);
	obs_data_set_default_int(s, "mouth_color", 0xFF101028);
	obs_data_set_default_double(s, "sway", 1.0);
	obs_data_set_default_double(s, "bounce", 1.0);
}

bool add_audio_sources(void *param, obs_source_t *src)
{
	if (obs_source_get_output_flags(src) & OBS_SOURCE_AUDIO) {
		const char *n = obs_source_get_name(src);
		obs_property_list_add_string(static_cast<obs_property_t *>(param), n, n);
	}
	return true;
}

obs_properties_t *sa_props(void *)
{
	obs_properties_t *p = obs_properties_create();

	obs_properties_add_path(p, "skin_path", "Skin PNG", OBS_PATH_FILE, "PNG skin (*.png)", nullptr);

	obs_property_t *l = obs_properties_add_list(p, "audio_source", "Audio source", OBS_COMBO_TYPE_LIST,
						    OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(l, "(none)", "");
	obs_enum_sources(add_audio_sources, l);
	obs_properties_add_float_slider(p, "threshold_db", "Talk threshold (dB)", -80.0, 0.0, 1.0);
	obs_properties_add_float_slider(p, "range_db", "Mouth range (dB)", 5.0, 50.0, 1.0);

	obs_properties_add_int(p, "width", "Canvas width", 100, 4096, 1);
	obs_properties_add_int(p, "height", "Canvas height", 100, 4096, 1);
	obs_properties_add_float_slider(p, "cam_yaw", "Turn (degrees)", -90.0, 90.0, 1.0);
	obs_properties_add_float_slider(p, "cam_pitch", "Tilt (degrees)", -30.0, 60.0, 1.0);
	obs_properties_add_float_slider(p, "cam_zoom", "Zoom", 0.3, 4.0, 0.05);

	obs_property_t *arms = obs_properties_add_list(p, "arm_mode", "Arm width", OBS_COMBO_TYPE_LIST,
						       OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(arms, "Auto-detect", 0);
	obs_property_list_add_int(arms, "Wide (Steve)", 1);
	obs_property_list_add_int(arms, "Slim (Alex)", 2);

	obs_properties_t *eyes = obs_properties_create();
	obs_property_t *et = obs_properties_add_list(eyes, "eye_type", "Eye type", OBS_COMBO_TYPE_LIST,
						     OBS_COMBO_FORMAT_INT);
	const char *names[kEyeTypeCount] = {"Skin default", "Dots", "Wide", "Happy", "Sleepy", "X", "Line"};
	for (int i = 0; i < kEyeTypeCount; i++)
		obs_property_list_add_int(et, names[i], i);
	obs_properties_add_color(eyes, "eye_color", "Eye color");
	obs_properties_add_int_slider(eyes, "eye_row", "Eye row", 2, 6, 1);
	obs_properties_add_int_slider(eyes, "eye_inset", "Eye inset (from side)", 0, 3, 1);
	obs_properties_add_int_slider(eyes, "eye_w", "Eye width (pixels)", 1, 3, 1);
	obs_properties_add_int_slider(eyes, "eye_h", "Eye height (pixels)", 1, 3, 1);
	obs_properties_add_group(p, "eyes_group", "Eyes", OBS_GROUP_NORMAL, eyes);

	obs_properties_t *blink = obs_properties_create();
	obs_properties_add_bool(blink, "blink_on", "Auto blink");
	obs_properties_add_color(blink, "blink_color", "Blink color");
	obs_properties_add_float_slider(blink, "blink_min", "Min interval (s)", 0.5, 10.0, 0.1);
	obs_properties_add_float_slider(blink, "blink_max", "Max interval (s)", 1.0, 15.0, 0.1);
	obs_properties_add_float_slider(blink, "blink_ms", "Blink length (ms)", 40.0, 500.0, 5.0);
	obs_properties_add_float_slider(blink, "double_chance", "Double blink chance (%)", 0.0, 100.0, 1.0);
	obs_properties_add_group(p, "blink_group", "Blinking", OBS_GROUP_NORMAL, blink);

	obs_properties_t *mouth = obs_properties_create();
	obs_properties_add_bool(mouth, "mouth_on", "Open mouth when talking");
	obs_properties_add_float_slider(mouth, "mouth_w", "Mouth width", 1.0, 6.0, 0.5);
	obs_properties_add_int_slider(mouth, "mouth_row", "Mouth row", 4, 7, 1);
	obs_property_t *om = obs_properties_add_list(mouth, "mouth_open_mode", "Open from",
						     OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(om, "Top", 0);
	obs_property_list_add_int(om, "Middle", 1);
	obs_property_list_add_int(om, "Bottom", 2);
	obs_properties_add_float_slider(mouth, "mouth_offset", "Vertical offset", -2.0, 2.0, 0.25);
	obs_properties_add_float_slider(mouth, "mouth_h", "Mouth max height", 1.0, 3.0, 0.25);
	obs_properties_add_color(mouth, "mouth_color", "Mouth color");
	obs_properties_add_group(p, "mouth_group", "Mouth", OBS_GROUP_NORMAL, mouth);

	obs_properties_add_bool(p, "guides", "Show alignment guides (pink = eyes, cyan = mouth)");
	obs_properties_add_bool(p, "sitting", "Sitting pose");
	obs_properties_add_float_slider(p, "sway", "Head sway", 0.0, 3.0, 0.05);
	obs_properties_add_float_slider(p, "bounce", "Talk bounce", 0.0, 3.0, 0.05);
	return p;
}

void hk_blink(void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed)
{
	if (pressed)
		start_blink(static_cast<Avatar *>(data), false);
}

void hk_eyes(void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed)
{
	if (!pressed)
		return;
	Avatar *a = static_cast<Avatar *>(data);
	a->eye_type = (a->eye_type + 1) % kEyeTypeCount;
	obs_data_t *st = obs_source_get_settings(a->self);
	obs_data_set_int(st, "eye_type", a->eye_type);
	obs_data_release(st);
}

void hk_sit(void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed)
{
	if (!pressed)
		return;
	Avatar *a = static_cast<Avatar *>(data);
	a->sitting = !a->sitting;
	obs_data_t *st = obs_source_get_settings(a->self);
	obs_data_set_bool(st, "sitting", a->sitting);
	obs_data_release(st);
}

void *sa_create(obs_data_t *settings, obs_source_t *source)
{
	Avatar *a = new Avatar();
	std::memset(&a->img, 0, sizeof(a->img));
	a->self = source;

	obs_enter_graphics();
	gs_sampler_info si;
	std::memset(&si, 0, sizeof(si));
	si.filter = GS_FILTER_POINT;
	si.address_u = GS_ADDRESS_CLAMP;
	si.address_v = GS_ADDRESS_CLAMP;
	si.address_w = GS_ADDRESS_CLAMP;
	si.max_anisotropy = 1;
	a->sampler = gs_samplerstate_create(&si);
	obs_leave_graphics();

	sa_update(a, settings);
	a->hk_blink = obs_hotkey_register_source(source, "skin_avatar.blink", "Skin Avatar: Blink", hk_blink, a);
	a->hk_eyes = obs_hotkey_register_source(source, "skin_avatar.eyes", "Skin Avatar: Next eye type", hk_eyes, a);
	a->hk_sit = obs_hotkey_register_source(source, "skin_avatar.sit", "Skin Avatar: Toggle sitting", hk_sit, a);
	return a;
}

void sa_destroy(void *data)
{
	Avatar *a = static_cast<Avatar *>(data);
	detach_audio(a);
	obs_enter_graphics();
	if (a->img_loaded)
		gs_image_file_free(&a->img);
	if (a->render)
		gs_texrender_destroy(a->render);
	if (a->sampler)
		gs_samplerstate_destroy(a->sampler);
	obs_leave_graphics();
	delete a;
}

uint32_t sa_width(void *data)
{
	return static_cast<Avatar *>(data)->width;
}

uint32_t sa_height(void *data)
{
	return static_cast<Avatar *>(data)->height;
}

void sa_tick(void *data, float dt)
{
	Avatar *a = static_cast<Avatar *>(data);
	a->t += dt;
	a->sit += ((a->sitting ? 1.f : 0.f) - a->sit) * std::min(1.f, dt * 6.f);

	if (!a->audio_src && !a->audio_name.empty()) {
		a->retry -= dt;
		if (a->retry <= 0.f) {
			a->retry = 1.f;
			attach_audio(a);
		}
	}

	float level = a->rms.load();
	uint64_t age = os_gettime_ns() - a->rms_time.load();
	if (age > 150000000ULL)
		level = 0.f;
	float db = 20.f * std::log10(level + 1e-9f);
	float target = std::clamp((db - a->thr_db) / std::max(1.f, a->range_db), 0.f, 1.f);
	float rate = target > a->open ? 28.f : 12.f;
	a->open += (target - a->open) * std::min(1.f, dt * rate);

	if (a->blink_on) {
		a->next_blink -= dt;
		if (a->next_blink <= 0.f) {
			start_blink(a, true);
			a->next_blink = rnd(a->blink_min, a->blink_max);
		}
	}
	if (a->blink_left > 0.f) {
		a->blink_left -= dt;
		if (a->blink_left <= 0.f && a->double_pending) {
			a->double_pending = false;
			a->double_gap = 0.1f;
		}
	} else if (a->double_gap > 0.f) {
		a->double_gap -= dt;
		if (a->double_gap <= 0.f)
			a->blink_left = a->blink_ms / 1000.f;
	}
}

void draw_scene(Avatar *a)
{
	TexInfo ti = {(float)a->img.cx, (float)a->img.cy, (float)a->img.cx / 64.f};
	bool modern = a->img.cy >= a->img.cx;
	bool slim = a->arm_mode == 2 || (a->arm_mode == 0 && a->detected_slim);
	float aw = slim ? 3.f : 4.f;
	float t = a->t;
	float open = a->open;

	float sp = a->sit * a->sit * (3.f - 2.f * a->sit);
	float jump = std::fabs(std::sin(t * 13.f)) * open * 1.2f * a->bounce * (1.f - 0.6f * sp);
	float breathe = std::sin(t * 2.f) * 0.2f;
	float head_yaw = (std::sin(t * 0.7f) * 0.07f + std::sin(t * 1.9f) * 0.02f) * a->sway;
	float head_pitch = (std::sin(t * 1.1f) * 0.04f + open * 0.06f * std::sin(t * 9.f)) * a->sway;
	float head_roll = std::sin(t * 0.5f) * 0.03f * a->sway;
	float swing = std::sin(t * 8.f) * 0.18f * open * a->bounce;
	float idle_arm = std::sin(t * 1.5f) * 0.03f;

	float aspect = (float)a->width / (float)a->height;
	float dist = 46.f / std::max(0.1f, a->cam_zoom);

	gs_projection_push();
	gs_perspective(45.f, aspect, 1.f, 500.f);
	gs_matrix_push();
	gs_matrix_identity();
	gs_matrix_translate3f(0.f, 0.f, -dist);
	gs_matrix_rotaa4f(1.f, 0.f, 0.f, a->cam_pitch * kPi / 180.f);
	gs_matrix_rotaa4f(0.f, 1.f, 0.f, a->cam_yaw * kPi / 180.f);
	gs_matrix_translate3f(0.f, -16.f + breathe + jump - 5.f * sp, 0.f);

	auto box = [&](float ux, float uy, float w, float h, float d, float cx, float cy, float cz, float inf,
		       bool mir) {
		gs_render_start(true);
		emit_box(ti, ux, uy, w, h, d, {cx, cy, cz}, inf, mir);
		gs_vertbuffer_t *vb = gs_render_save();
		gs_load_vertexbuffer(vb);
		gs_draw(GS_TRIS, 0, 0);
		gs_vertexbuffer_destroy(vb);
	};

	gs_effect_t *eff = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	gs_eparam_t *img_p = gs_effect_get_param_by_name(eff, "image");
	gs_effect_set_texture(img_p, a->img.texture);
	gs_effect_set_next_sampler(img_p, a->sampler);
	auto parts = [&](int ov) {
		{
			float inf = ov ? 0.25f : 0.f;
			float uo = ov ? 16.f : 0.f;

			gs_matrix_push();
			gs_matrix_translate3f(-2.f, 12.f, 0.f);
			gs_matrix_rotaa4f(0.f, 1.f, 0.f, -0.314f * sp);
			gs_matrix_rotaa4f(1.f, 0.f, 0.f, -1.4137f * sp);
			box(0, 16 + uo, 4, 12, 4, 0, -6, 0, inf, false);
			gs_matrix_pop();

			gs_matrix_push();
			gs_matrix_translate3f(2.f, 12.f, 0.f);
			gs_matrix_rotaa4f(0.f, 1.f, 0.f, 0.314f * sp);
			gs_matrix_rotaa4f(1.f, 0.f, 0.f, -1.4137f * sp);
			if (modern)
				box(ov ? 0 : 16, 48, 4, 12, 4, 0, -6, 0, inf, false);
			else
				box(0, 16, 4, 12, 4, 0, -6, 0, inf, true);
			gs_matrix_pop();

			box(16, 16 + uo, 8, 12, 4, 0, 18, 0, inf, false);

			gs_matrix_push();
			gs_matrix_translate3f(-4.f - aw / 2.f, 24.f, 0.f);
			gs_matrix_rotaa4f(1.f, 0.f, 0.f, -swing + idle_arm - 0.628f * sp);
			gs_matrix_rotaa4f(0.f, 0.f, 1.f, 0.03f);
			box(40, 16 + uo, aw, 12, 4, 0, -6, 0, inf, false);
			gs_matrix_pop();

			gs_matrix_push();
			gs_matrix_translate3f(4.f + aw / 2.f, 24.f, 0.f);
			gs_matrix_rotaa4f(1.f, 0.f, 0.f, swing - idle_arm - 0.628f * sp);
			gs_matrix_rotaa4f(0.f, 0.f, 1.f, -0.03f);
			if (modern)
				box(ov ? 48 : 32, 48, aw, 12, 4, 0, -6, 0, inf, false);
			else
				box(40, 16, aw, 12, 4, 0, -6, 0, inf, true);
			gs_matrix_pop();

			gs_matrix_push();
			gs_matrix_translate3f(0.f, 24.f, 0.f);
			gs_matrix_rotaa4f(0.f, 1.f, 0.f, head_yaw);
			gs_matrix_rotaa4f(1.f, 0.f, 0.f, head_pitch);
			gs_matrix_rotaa4f(0.f, 0.f, 1.f, head_roll);
			box(ov ? 32 : 0, 0, 8, 8, 8, 0, 4, 0, ov ? 0.5f : 0.f, false);
			gs_matrix_pop();
		}
	};

	while (gs_effect_loop(eff, "Draw"))
		parts(0);

	gs_effect_t *solid = obs_get_base_effect(OBS_EFFECT_SOLID);
	gs_eparam_t *cp = gs_effect_get_param_by_name(solid, "color");
	vec4 tone, ecol, mcol, bcol, white;
	vec4_set(&tone, a->tone[0], a->tone[1], a->tone[2], 1.f);
	vec4_set(&white, 0.96f, 0.96f, 0.96f, 1.f);
	ecol = color_from(a->eye_color);
	mcol = color_from(a->mouth_color);
	bcol = color_from(a->blink_color);

	while (gs_effect_loop(solid, "Solid")) {
		gs_matrix_push();
		gs_matrix_translate3f(0.f, 24.f, 0.f);
		gs_matrix_rotaa4f(0.f, 1.f, 0.f, head_yaw);
		gs_matrix_rotaa4f(1.f, 0.f, 0.f, head_pitch);
		gs_matrix_rotaa4f(0.f, 0.f, 1.f, head_roll);

		int n = 0;
		auto rect = [&](float c0, float r0, float c1, float r1, const vec4 &col) {
			solid_rect(cp, col, -4.f + c0, 8.f - r0, -4.f + c1, 8.f - r1, 4.02f + 0.002f * n++);
		};

		bool closed = a->blink_left > 0.f;
		float ey = (float)a->eye_row;
		float ew = (float)a->eye_w;
		float eh = (float)a->eye_h;
		float sx = ew / 2.f;
		float sy = eh / 2.f;
		for (int side = 0; side < 2; side++) {
			float ex = side == 0 ? (float)a->eye_inset : 8.f - (float)a->eye_inset - ew;
			auto er = [&](float x0, float y0, float x1, float y1, const vec4 &col) {
				rect(ex + x0 * sx, ey + y0 * sy, ex + x1 * sx, ey + y1 * sy, col);
			};
			if (closed) {
				rect(ex, ey, ex + ew, ey + eh, bcol);
				continue;
			}
			if (a->eye_type != 0)
				rect(ex, ey, ex + ew, ey + eh, tone);
			switch (a->eye_type) {
			case 1:
				er(0.5f, 0.f, 1.5f, 2.f, ecol);
				break;
			case 2:
				er(0.f, 0.f, 2.f, 2.f, white);
				er(0.5f, 0.5f, 1.5f, 1.5f, ecol);
				break;
			case 3:
				er(0.f, 0.5f, 2.f, 1.f, ecol);
				er(0.f, 1.f, 0.5f, 1.5f, ecol);
				er(1.5f, 1.f, 2.f, 1.5f, ecol);
				break;
			case 4:
				er(0.f, 1.f, 2.f, 2.f, white);
				er(0.5f, 1.f, 1.5f, 2.f, ecol);
				er(0.f, 0.75f, 2.f, 1.f, ecol);
				break;
			case 5:
				er(0.f, 0.f, 0.5f, 0.5f, ecol);
				er(1.5f, 0.f, 2.f, 0.5f, ecol);
				er(0.75f, 0.75f, 1.25f, 1.25f, ecol);
				er(0.f, 1.5f, 0.5f, 2.f, ecol);
				er(1.5f, 1.5f, 2.f, 2.f, ecol);
				break;
			case 6:
				er(0.f, 1.f, 2.f, 1.5f, ecol);
				break;
			default:
				break;
			}
		}

		float mw = a->mouth_w;
		float mx0 = 4.f - mw / 2.f;
		float mbase = (float)a->mouth_row + a->mouth_offset;
		float closed_h = 0.5f;

		auto mouth_span = [&](float h, float &top, float &bot) {
			switch (a->mouth_open_mode) {
			case 0:
				top = mbase;
				bot = mbase + h;
				break;
			case 2:
				top = mbase + closed_h - h;
				bot = mbase + closed_h;
				break;
			default:
				top = mbase + closed_h * 0.5f - h * 0.5f;
				bot = mbase + closed_h * 0.5f + h * 0.5f;
				break;
			}
			top = std::max(0.f, top);
			bot = std::min(8.f, bot);
		};

		float mh = closed_h + open * (a->mouth_h - closed_h);
		float mt, mb;
		mouth_span(mh, mt, mb);
		if (a->mouth_on && open > 0.1f)
			rect(mx0, mt, mx0 + mw, mb, mcol);

		if (a->guides) {
			vec4 g1, g2;
			vec4_set(&g1, 1.f, 0.f, 1.f, 0.55f);
			vec4_set(&g2, 0.f, 1.f, 1.f, 0.55f);
			for (int side = 0; side < 2; side++) {
				float ex = side == 0 ? (float)a->eye_inset : 8.f - (float)a->eye_inset - ew;
				rect(ex, ey, ex + ew, ey + eh, g1);
			}
			float gt, gb;
			mouth_span(a->mouth_h, gt, gb);
			rect(mx0, gt, mx0 + mw, gb, g2);
		}
		gs_matrix_pop();
	}

	if (modern) {
		gs_effect_set_texture(img_p, a->img.texture);
		gs_effect_set_next_sampler(img_p, a->sampler);
		while (gs_effect_loop(eff, "Draw"))
			parts(1);
	}

	gs_matrix_pop();
	gs_projection_pop();
}

void sa_render(void *data, gs_effect_t *)
{
	Avatar *a = static_cast<Avatar *>(data);
	if (!a->img_loaded || !a->img.loaded || !a->img.texture)
		return;
	if (!a->render)
		a->render = gs_texrender_create(GS_RGBA, GS_Z24_S8);

	gs_texrender_reset(a->render);
	if (gs_texrender_begin(a->render, a->width, a->height)) {
		vec4 clear;
		vec4_zero(&clear);
		gs_clear(GS_CLEAR_COLOR | GS_CLEAR_DEPTH, &clear, 1.f, 0);
		gs_enable_depth_test(true);
		gs_depth_function(GS_LEQUAL);
		gs_set_cull_mode(GS_NEITHER);
		gs_blend_state_push();
		gs_blend_function_separate(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA, GS_BLEND_ONE,
					   GS_BLEND_INVSRCALPHA);
		draw_scene(a);
		gs_blend_state_pop();
		gs_enable_depth_test(false);
		gs_texrender_end(a->render);
	}

	gs_texture_t *tex = gs_texrender_get_texture(a->render);
	if (!tex)
		return;
	gs_effect_t *eff = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	gs_eparam_t *p = gs_effect_get_param_by_name(eff, "image");
	gs_effect_set_texture(p, tex);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
	while (gs_effect_loop(eff, "Draw"))
		gs_draw_sprite(tex, GS_FLIP_V, a->width, a->height);
	gs_blend_state_pop();
}

obs_source_info g_info;

} // namespace

bool obs_module_load(void)
{
	std::memset(&g_info, 0, sizeof(g_info));
	g_info.id = "skin_avatar";
	g_info.type = OBS_SOURCE_TYPE_INPUT;
	g_info.output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW;
	g_info.get_name = sa_name;
	g_info.create = sa_create;
	g_info.destroy = sa_destroy;
	g_info.update = sa_update;
	g_info.get_defaults = sa_defaults;
	g_info.get_properties = sa_props;
	g_info.get_width = sa_width;
	g_info.get_height = sa_height;
	g_info.video_tick = sa_tick;
	g_info.video_render = sa_render;
	g_info.icon_type = OBS_ICON_TYPE_IMAGE;
	obs_register_source(&g_info);
	obs_log(LOG_INFO, "skin avatar plugin loaded (version %s)", PLUGIN_VERSION);
	return true;
}

void obs_module_unload(void) {}
