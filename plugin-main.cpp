#include <obs-module.h>
#include <obs-frontend-api.h>
#include <graphics/graphics.h>
#include <graphics/image-file.h>
#include <graphics/vec3.h>
#include <graphics/vec4.h>
#include <graphics/matrix4.h>
#include <util/platform.h>
#include <plugin-support.h>
#include <curl/curl.h>
#include <zlib.h>

#include <QColor>
#include <QColorDialog>
#include <QComboBox>
#include <QCoreApplication>
#include <QCursor>
#include <QFont>
#include <QGridLayout>
#include <QGroupBox>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QLabel>
#include <QImage>
#include <QFile>
#include <QFileInfo>
#include <QPushButton>
#include <QScreen>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <set>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

OBS_DECLARE_MODULE()

namespace {

const float kPi = 3.14159265f;
const float kTanHalfFov = 0.41421356f; // tan(22.5 degrees): the scene uses a 45 degree field of view
std::mt19937 g_rng{std::random_device{}()};
constexpr const char *kSourceId = "skin_avatar";

// Cursor position, normalised to -1..1 across the chosen monitor.
// Written by a Qt timer on the UI thread, read by the render thread.
std::atomic<float> g_cursor_x{0.f};
std::atomic<float> g_cursor_y{0.f};
std::atomic<int> g_cursor_mode{0};
std::atomic<bool> g_mc_force{false};
std::atomic<float> g_link_hurt{0.f};
std::atomic<float> g_hurt_test{0.f};
std::atomic<bool> g_assets_force{false};
std::mutex g_assets_mu;
std::string g_assets_root;

std::string assets_root_get()
{
	std::lock_guard<std::mutex> lk(g_assets_mu);
	return g_assets_root;
}

void assets_root_set(const std::string &v)
{
	std::lock_guard<std::mutex> lk(g_assets_mu);
	g_assets_root = v;
}

std::string eff_dir(const std::string &setting, const std::string &assets_dir, bool auto_on, const char *sub)
{
	if (!setting.empty()) return setting;
	if (!assets_dir.empty()) return assets_dir + sub;
	if (auto_on) {
		const std::string r = assets_root_get();
		if (!r.empty()) return r + sub;
	}
	return std::string();
}

float rnd(float a, float b)
{
	return std::uniform_real_distribution<float>(a, b)(g_rng);
}

float nz(float t, float s)
{
	return (std::sin(t + s) + 0.6f * std::sin(t * 2.31f + s * 1.7f) + 0.3f * std::sin(t * 3.73f + s * 2.9f)) / 1.9f;
}

struct V3 { float x, y, z; };
struct TexInfo { float w, h, k; };

struct Spring {
	float x = 0.f, v = 0.f;
	void step(float target, float k, float d, float dt)
	{
		float a = k * (target - x) - d * v;
		v += a * dt;
		x += v * dt;
	}
};

struct Pose {
	float lean, drop, lift, hp, hy, hr, arx, arz, alx, alz, legx, legy;
	float lsr, lsl, elr, ell, knr, knl, fzr, fzl;
};

struct ModelFace {
	float uv[4] = {0.f, 0.f, 16.f, 16.f};
	std::string texture;
	int rotation = 0;
	bool explicitUV = false;
	float uvScale = 16.f;
};
struct ModelElement {
	float from[3] = {0.f, 0.f, 0.f};
	float to[3] = {16.f, 16.f, 16.f};
	bool hasRotation = false;
	float rotOrigin[3] = {8.f, 8.f, 8.f};
	char rotAxis = 'y';
	float rotAngle = 0.f;
	std::map<std::string, ModelFace> faces;
};
struct DisplayTransform {
	float rotation[3] = {0.f, 0.f, 0.f};
	float translation[3] = {0.f, 0.f, 0.f};
	float scale[3] = {1.f, 1.f, 1.f};
};
struct JsonValue {
	enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
	bool b = false; double n = 0.0; std::string str;
	std::vector<JsonValue> arr; std::map<std::string, JsonValue> obj;
	const JsonValue *get(const std::string &k) const { auto i=obj.find(k); return i==obj.end()?nullptr:&i->second; }
	double number(const std::string &k, double d=0.0) const { auto v=get(k); return v&&v->type==NUM?v->n:d; }
	std::string string(const std::string &k, const char *d="") const { auto v=get(k); return v&&v->type==STR?v->str:std::string(d); }
};
class JsonParser {
	const char *p, *end;
	void ws(){ while(p<end && (*p==' '||*p=='\t'||*p=='\r'||*p=='\n')) ++p; }
	bool string(std::string &out){
		if(p>=end||*p!='"') return false; ++p; out.clear();
		while(p<end && *p!='"'){
			char c=*p++;
			if(c=='\\'){
				if(p>=end) return false; c=*p++;
				switch(c){case '"':case '\\':case '/':out+=c;break;case 'b':out+='\b';break;case 'f':out+='\f';break;case 'n':out+='\n';break;case 'r':out+='\r';break;case 't':out+='\t';break;default:return false;}
			}else out+=c;
		}
		if(p>=end) return false; ++p; return true;
	}
	bool value(JsonValue &v){
		ws(); if(p>=end) return false;
		if(*p=='{') return object(v); if(*p=='[') return array(v);
		if(*p=='"'){v.type=JsonValue::STR;return string(v.str);}
		if(end-p>=4 && std::strncmp(p,"true",4)==0){p+=4;v.type=JsonValue::BOOL;v.b=true;return true;}
		if(end-p>=5 && std::strncmp(p,"false",5)==0){p+=5;v.type=JsonValue::BOOL;v.b=false;return true;}
		if(end-p>=4 && std::strncmp(p,"null",4)==0){p+=4;v.type=JsonValue::NUL;return true;}
		char *e=nullptr; v.n=std::strtod(p,&e); if(e==p||e>end) return false; p=e;v.type=JsonValue::NUM;return true;
	}
	bool object(JsonValue &v){
		v.type=JsonValue::OBJ; ++p; ws(); if(p<end&&*p=='}'){++p;return true;}
		while(p<end){std::string k;if(!string(k))return false;ws();if(p>=end||*p++!=':')return false;JsonValue x;if(!value(x))return false;v.obj[k]=std::move(x);ws();if(p>=end)return false;if(*p=='}'){++p;return true;}if(*p++!=',')return false;ws();}return false;
	}
	bool array(JsonValue &v){
		v.type=JsonValue::ARR; ++p; ws(); if(p<end&&*p==']'){++p;return true;}
		while(p<end){JsonValue x;if(!value(x))return false;v.arr.push_back(std::move(x));ws();if(p>=end)return false;if(*p==']'){++p;return true;}if(*p++!=',')return false;}return false;
	}
public:
	explicit JsonParser(const std::string &s):p(s.data()),end(s.data()+s.size()){}
	bool parse(JsonValue &v){if(!value(v))return false;ws();return p==end;}
};

struct HeldItem {
	std::string name;
	gs_texture_t *tex = nullptr;
	gs_texture_t *top = nullptr;
	gs_texture_t *bottom = nullptr;
	std::vector<uint8_t> alpha;
	int w = 0;
	int h = 0;
	int texh = 0;
	int mode = 0;
	float tint[3] = {1.f, 1.f, 1.f};
	bool tint_top = false;
	bool is3D = false;
	bool useAvatarSkin = false;
	std::string specialKind;
	std::vector<ModelElement> elements;
	std::map<std::string, std::string> textureVariables;
	std::map<std::string, gs_texture_t *> faceTextures;
	std::map<std::string, DisplayTransform> display;
	DisplayTransform itemTransform;
	bool hasItemTransform = false;
};

struct Particle {
	float x, y, z, vx, vy, vz, life, maxlife, seed, size, rot, spin;
	int ci;
};

const int kEyeTypeCount = 7;
const int kPoseCount = 14;
const int kExprCount = 8;
const int kViewCount = 5;
const int kFxCount = 12;
const int kArmorMatCount = 6;

const char *const kArmorNames[kArmorMatCount] = {"None", "Chainmail", "Iron", "Gold", "Diamond", "Netherite"};
const char *const kArmorFiles[kArmorMatCount] = {"", "chainmail", "iron", "gold", "diamond", "netherite"};
const char *const kArmorKeys[4] = {"armor_helmet", "armor_chest", "armor_legs", "armor_boots"};
const char *const kFoilKeys[6] = {"foil_helmet", "foil_chest", "foil_legs", "foil_boots", "foil_main", "foil_off"};

const char *kDefaultMap = "........\n"
			  "........\n"
			  "........\n"
			  "........\n"
			  ".17..82.\n"
			  "........\n"
			  "..5555..\n"
			  "...66...";

// Particle shader: samples the sprite, multiplies by a tint colour and alpha.
// (OBS's built-in default effect cannot tint, which is why leaves and confetti looked grey.)
const char *kTintEffect = R"(
uniform float4x4 ViewProj;
uniform texture2d image;
uniform float4 tint = {1.0, 1.0, 1.0, 1.0};
uniform float4 flash = {0.0, 0.0, 0.0, 0.0};
uniform float glint_amount = 0.0;
uniform float glint_time = 0.0;

sampler_state def_sampler {
	Filter   = Point;
	AddressU = Clamp;
	AddressV = Clamp;
};

struct VertInOut {
	float4 pos : POSITION;
	float2 uv  : TEXCOORD0;
};

VertInOut VSTint(VertInOut vert_in)
{
	VertInOut vert_out;
	vert_out.pos = mul(float4(vert_in.pos.xyz, 1.0), ViewProj);
	vert_out.uv  = vert_in.uv;
	return vert_out;
}

float4 PSTint(VertInOut vert_in) : TARGET
{
	float4 c = image.Sample(def_sampler, vert_in.uv);

	// Transparent texels must not write to the depth buffer. Discard them
	// before the fragment reaches the depth/blend stages, while preserving
	// partially transparent texels for antialiasing and translucent effects.
	clip(c.a - 0.01);

	float2 g = vert_in.uv * 8.0;
	float b1 = 0.5 + 0.5 * sin((g.x + g.y * 0.5) * 6.2831853 + glint_time * 2.2);
	float b2 = 0.5 + 0.5 * sin((g.y - g.x * 0.4) * 5.0 - glint_time * 1.5);
	float k = smoothstep(0.35, 1.0, b1 * b2 + 0.1 * b1);
	float3 rgb = c.rgb * tint.rgb + flash.rgb + float3(0.55, 0.28, 1.0) * k * glint_amount;
	return float4(rgb, c.a * tint.a);
}

technique Draw
{
	pass
	{
		vertex_shader = VSTint(vert_in);
		pixel_shader  = PSTint(vert_in);
	}
}
)";

struct Avatar {
	obs_source_t *self = nullptr;
	obs_source_t *audio_src = nullptr;
	std::string audio_name;
	std::string skin_path;
	std::string particle_dir;
	std::string cape_path;

	gs_texture_t *skin_texture = nullptr;
	gs_texture_t *cape_texture = nullptr;
	bool show_outer_layer = true;
	bool skin_layers = true;
	float layer_depth = 0.6f;
	bool cape_enabled = true;
	float cape_strength = 1.0f;
	Spring cape_spring;
	uint32_t skin_width = 0;
	uint32_t skin_height = 0;
	std::vector<uint8_t> overlay_alpha;
	bool img_loaded = false;
	gs_texrender_t *render = nullptr;
	gs_samplerstate_t *sampler = nullptr;
	gs_effect_t *fx_effect = nullptr;
	float tone[3] = {0.8f, 0.6f, 0.5f};
	float facepx[8][8][3];
	bool detected_slim = false;

	uint32_t width = 800;
	uint32_t height = 1000;
	float thr_db = -45.f;
	float range_db = 20.f;
	float cam_yaw = 20.f;
	float cam_pitch = 15.f;
	float cam_zoom = 1.f;
	float position_x = -50.f;
	float position_y = -10.f;
	int view_preset = 0;
	int arm_mode = 0;
	int pose = 0;
	int expression = 0;
	bool sitting = false;
	bool link_on = false;

	bool cursor_follow = false;
	int cursor_mode = 0;
	float cursor_strength = 1.f;
	bool cursor_invert = false;
	bool cursor_eyes = true;

	int face_mode = 0;
	uint8_t fmap[8][8];
	int eye_type = 0;
	int eye_row = 4;
	int eye_inset = 1;
	int eye_w = 2;
	int eye_h = 2;
	bool guides = false;
	uint32_t eye_color = 0xFF181818;
	uint32_t blink_color = 0xFF181818;
	bool blink_on = true;
	float blink_min = 2.f;
	float blink_max = 6.f;
	float blink_ms = 140.f;
	float double_chance = 15.f;
	bool mouth_on = true;
	int mouth_style = 0;
	float mouth_w = 4.f;
	int mouth_row = 6;
	int mouth_open_mode = 1;
	float mouth_offset = 0.5f;
	float mouth_h = 1.5f;
	uint32_t mouth_color = 0xFF101028;
	float sway = 1.f;
	float bounce = 1.f;

	int fx_type = 0;
	float fx_density = 1.f;
	float fx_speed = 1.f;
	float fx_size = 1.f;
	float fx_wind = 0.f;
	std::vector<Particle> particles;
	std::vector<gs_texture_t *> fx_textures[kFxCount];
	bool fx_ready = false;
	int fx_active = -1;
	int fx_active_count = 0;

	int armor_mat[4] = {0, 0, 0, 0};
	std::string armor_dir;
	gs_texture_t *armor_tex[4] = {nullptr, nullptr, nullptr, nullptr};
	uint32_t armor_w[4] = {64, 64, 64, 64};
	uint32_t armor_h[4] = {32, 32, 32, 32};

	bool assets_auto = false;
	HeldItem held[2];
	std::string item_dir;
	int held_style = 1;
	bool foil[6] = {false, false, false, false, false, false};
	int light_mode = 0;
	float light_strength = 1.f;
	float light_angle = 0.f;

	std::atomic<float> rms{0.f};
	std::atomic<uint64_t> rms_time{0};
	float open = 0.f;
	float prev_open = 0.f;
	float talk = 0.f;
	float t = 0.f;
	float blink_left = 0.f;
	float next_blink = 3.f;
	float double_gap = 0.f;
	bool double_pending = false;
	float retry = 0.f;

	Pose cur;
	Spring bob, nod, hy, hp, hr, armR, armL;
	float yaw_eff = 20.f;
	float sway_x = 0.f;
	float sway_roll = 0.f;
	float next_look = 1.f;
	float look_yaw = 0.f;
	float look_pitch = 0.f;
	float look_roll = 0.f;
	int gaze_x = 0;
	int gaze_y = 0;
	bool brow_up = false;

	obs_hotkey_id hk_blink = OBS_INVALID_HOTKEY_ID;
	obs_hotkey_id hk_eyes = OBS_INVALID_HOTKEY_ID;
	obs_hotkey_id hk_sit = OBS_INVALID_HOTKEY_ID;
	obs_hotkey_id hk_pose = OBS_INVALID_HOTKEY_ID;
	obs_hotkey_id hk_expr = OBS_INVALID_HOTKEY_ID;
	obs_hotkey_id hk_view = OBS_INVALID_HOTKEY_ID;
};

/* ---------- audio ---------- */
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

/* ---------- skin ---------- */
void load_skin(Avatar *a)
{
	obs_enter_graphics();
	if (a->skin_texture) {
		gs_texture_destroy(a->skin_texture);
		a->skin_texture = nullptr;
	}
	obs_leave_graphics();

	a->img_loaded = false;
	a->skin_width = 0;
	a->skin_height = 0;
	a->overlay_alpha.clear();
	a->detected_slim = false;

	if (a->skin_path.empty())
		return;

	QImage image(QString::fromUtf8(a->skin_path.c_str()));
	if (image.isNull()) {
		obs_log(LOG_WARNING, "[skin-avatar] could not read skin image '%s'", a->skin_path.c_str());
		return;
	}

	image = image.convertToFormat(QImage::Format_RGBA8888);
	if (image.isNull() || image.width() < 64 || image.height() < 32)
		return;

	const uint32_t w = (uint32_t)image.width();
	const uint32_t h = (uint32_t)image.height();
	const float k = w / 64.f;

	auto at = [&](float ux, float uy) -> const uint8_t * {
		uint32_t x = (uint32_t)(ux * k);
		uint32_t y = (uint32_t)(uy * k);
		x = std::min(x, w - 1);
		y = std::min(y, h - 1);
		return image.constScanLine((int)y) + (size_t)x * 4;
	};

	const uint8_t *p = at(8.f, 13.f);
	a->tone[0] = p[0] / 255.f;
	a->tone[1] = p[1] / 255.f;
	a->tone[2] = p[2] / 255.f;

	for (int r = 0; r < 8; r++) {
		for (int c = 0; c < 8; c++) {
			const uint8_t *q = at(8.5f + c, 8.5f + r);
			a->facepx[r][c][0] = q[0] / 255.f;
			a->facepx[r][c][1] = q[1] / 255.f;
			a->facepx[r][c][2] = q[2] / 255.f;
		}
	}

	if (h >= w)
		a->detected_slim = at(55.f, 25.f)[3] == 0;

	// Keep a 64x64 alpha mask so transparent outer-layer texels do not
	// generate geometry. Sampling the center also supports 128x128 skins.
	a->overlay_alpha.assign(64 * 64, 0);
	for (int py = 0; py < 64; ++py) {
		for (int px = 0; px < 64; ++px) {
			const uint8_t *sample = at(px + 0.5f, py + 0.5f);
			a->overlay_alpha[(size_t)py * 64 + px] = sample[3];
		}
	}

	obs_enter_graphics();
	a->skin_texture = gs_texture_create_from_file(a->skin_path.c_str());
	obs_leave_graphics();

	if (!a->skin_texture)
		return;

	a->skin_width = w;
	a->skin_height = h;
	a->img_loaded = true;
}

void load_cape(Avatar *a)
{
	if (a->cape_texture) {
		gs_texture_destroy(a->cape_texture);
		a->cape_texture = nullptr;
	}
	if (a->cape_path.empty()) return;
	a->cape_texture = gs_texture_create_from_file(a->cape_path.c_str());
}

void parse_face_map(Avatar *a, const std::string &txt)
{
	std::memset(a->fmap, 0, sizeof(a->fmap));
	int r = 0, c = 0;
	for (char ch : txt) {
		if (ch == '\r') continue;
		if (ch == '\n') {
			r++; c = 0;
			if (r >= 8) break;
			continue;
		}
		if (c < 8)
			a->fmap[r][c] = (ch >= '1' && ch <= '8') ? (uint8_t)(ch - '0') : 0;
		c++;
	}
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

/* ---------- geometry ---------- */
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

void emit_box(const TexInfo &t, float ux, float uy, float w, float h, float d, V3 c, float inf, bool mirror,
	      int r0 = 0, int rn = -1, int mask = 63)
{
	if (rn < 0) rn = (int)h - r0;
	const bool top_end = r0 == 0;
	const bool bot_end = r0 + rn >= (int)h;

	float hx = w / 2 + inf, hy = h / 2 + inf, hz = d / 2 + inf;
	float x0 = c.x - hx, x1 = c.x + hx;
	float z0 = c.z - hz, z1 = c.z + hz;
	float unit = (hy * 2.f) / h;
	float y1 = c.y + hy - (float)r0 * unit;
	float y0 = c.y + hy - (float)(r0 + rn) * unit;

	auto face = [&](V3 a, V3 b, V3 cc, V3 dd, float px, float py, float pw, float ph) {
		float u0 = px * t.k / t.w, u1 = (px + pw) * t.k / t.w;
		float v0 = py * t.k / t.h, v1 = (py + ph) * t.k / t.h;
		if (mirror) std::swap(u0, u1);
		emit_quad(a, b, cc, dd, u0, v0, u1, v1);
	};

	const float row0 = uy + d + (float)r0;
	if (mask & 1)
		face({x0, y1, z1}, {x1, y1, z1}, {x1, y0, z1}, {x0, y0, z1}, ux + d, row0, w, (float)rn);
	if (mask & 2)
		face({x1, y1, z0}, {x0, y1, z0}, {x0, y0, z0}, {x1, y0, z0}, ux + d + w + d, row0, w, (float)rn);
	if (mask & 4) {
		if (top_end)
			face({x0, y1, z0}, {x1, y1, z0}, {x1, y1, z1}, {x0, y1, z1}, ux + d, uy, w, d);
		else
			face({x0, y1, z0}, {x1, y1, z0}, {x1, y1, z1}, {x0, y1, z1}, ux + d, row0 + 0.5f, w, 0.f);
	}
	if (mask & 8) {
		if (bot_end)
			face({x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, ux + d + w, uy, w, d);
		else
			face({x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, ux + d, row0 + (float)rn - 0.5f, w, 0.f);
	}
	float rx = mirror ? ux + d + w : ux;
	float lx = mirror ? ux : ux + d + w;
	if (mask & 16)
		face({x0, y1, z0}, {x0, y1, z1}, {x0, y0, z1}, {x0, y0, z0}, rx, row0, d, (float)rn);
	if (mask & 32)
		face({x1, y1, z1}, {x1, y1, z0}, {x1, y0, z0}, {x1, y0, z1}, lx, row0, d, (float)rn);
}

static int g_emit_mask = 63;

// A single visible outer-layer texel becomes a small textured voxel. All six
// faces sample the center of the same skin texel, so its color wraps around
// the raised pixel instead of remaining a flat polygon.
void emit_skin_voxel(const TexInfo &t, int px, int py, float x0, float x1,
		     float y0, float y1, float z0, float z1)
{
	float u = (px + 0.5f) * t.k / t.w;
	float v = (py + 0.5f) * t.k / t.h;
	auto q = [&](int bit, V3 a, V3 b, V3 c, V3 d) {
		if (g_emit_mask & bit) emit_quad(a, b, c, d, u, v, u, v);
	};
	q(1, {x0,y1,z1}, {x1,y1,z1}, {x1,y0,z1}, {x0,y0,z1});
	q(2, {x1,y1,z0}, {x0,y1,z0}, {x0,y0,z0}, {x1,y0,z0});
	q(4, {x0,y1,z0}, {x1,y1,z0}, {x1,y1,z1}, {x0,y1,z1});
	q(8, {x0,y0,z0}, {x1,y0,z0}, {x1,y0,z1}, {x0,y0,z1});
	q(16, {x0,y1,z0}, {x0,y1,z1}, {x0,y0,z1}, {x0,y0,z0});
	q(32, {x1,y1,z1}, {x1,y1,z0}, {x1,y0,z0}, {x1,y0,z1});
}


void emit_voxel_box(const TexInfo &t, const std::vector<uint8_t> &alpha,
		    float ux, float uy, float w, float h, float d, V3 c,
		    float inflation, float depth, bool mirror, int r0 = 0, int rn = -1)
{
	const int H = (int)h;
	if (rn < 0) rn = H - r0;
	const bool top_end = r0 == 0;
	const bool bot_end = r0 + rn >= H;

	const float hx = w * 0.5f + inflation;
	const float hy = h * 0.5f + inflation;
	const float hz = d * 0.5f + inflation;
	const float x0 = c.x - hx, x1 = c.x + hx;
	const float y0 = c.y - hy, y1 = c.y + hy;
	const float z0 = c.z - hz, z1 = c.z + hz;

	auto visible = [&](int x, int y) {
		return x >= 0 && x < 64 && y >= 0 && y < 64 &&
		       alpha.size() == 4096 && alpha[(size_t)y * 64 + x] > 0;
	};

	auto tex_x = [&](int start, int count, int col) {
		return start + (mirror ? count - 1 - col : col);
	};

	const float thick = std::max(0.05f, depth);
	const float sx = (x1 - x0) / w;
	const float step_y = (y1 - y0) / h;
	const float sz = (z1 - z0) / d;

	// Front and back faces.
	for (int row = r0; row < r0 + rn; ++row) {
		for (int col = 0; col < (int)w; ++col) {
			int fy = (int)uy + (int)d + row;
			int fx = tex_x((int)ux + (int)d, (int)w, col);

			float xa = x0 + col * sx;
			float xb = x0 + (col + 1) * sx;
			float ya = y1 - (row + 1) * step_y;
			float yb = y1 - row * step_y;

			// Front: most thickness extends outward.
			if (visible(fx, fy)) {
				emit_skin_voxel(t, fx, fy,
					xa, xb, ya, yb,
					z1 - thick * 0.35f,
					z1 + thick * 0.65f);
			}

			int by = fy;
			int bx = tex_x((int)(ux + d + w + d), (int)w, col);

			// Back: most thickness extends outward.
			if (visible(bx, by)) {
				emit_skin_voxel(t, bx, by,
					x1 - (col + 1) * sx,
					x1 - col * sx,
					ya, yb,
					z0 - thick * 0.65f,
					z0 + thick * 0.35f);
			}
		}
	}

	// Top and bottom faces.
	for (int row = 0; row < (int)d; ++row) {
		for (int col = 0; col < (int)w; ++col) {
			int tx = tex_x((int)ux + (int)d, (int)w, col);
			int ty = (int)uy + row;

			float xa = x0 + col * sx;
			float xb = x0 + (col + 1) * sx;
			float za = z0 + row * sz;
			float zb = z0 + (row + 1) * sz;

			// Top.
			if (top_end && visible(tx, ty)) {
				emit_skin_voxel(t, tx, ty,
					xa, xb,
					y1 - thick * 0.35f,
					y1 + thick * 0.65f,
					za, zb);
			}

			int bx = tex_x((int)(ux + d + w), (int)w, col);

			// Bottom.
			if (bot_end && visible(bx, ty)) {
				emit_skin_voxel(t, bx, ty,
					xa, xb,
					y0 - thick * 0.65f,
					y0 + thick * 0.35f,
					za, zb);
			}
		}
	}

	// Character-left and character-right side faces.
	const int right_u = mirror ? (int)(ux + d + w) : (int)ux;
	const int left_u = mirror ? (int)ux : (int)(ux + d + w);

	for (int row = r0; row < r0 + rn; ++row) {
		for (int col = 0; col < (int)d; ++col) {
			int sy = (int)uy + (int)d + row;

			float ya = y1 - (row + 1) * step_y;
			float yb = y1 - row * step_y;
			float za = z0 + col * sz;
			float zb = z0 + (col + 1) * sz;

			int lx = tex_x(right_u, (int)d, col);

			// Left.
			if (visible(lx, sy)) {
				emit_skin_voxel(t, lx, sy,
					x0 - thick * 0.65f,
					x0 + thick * 0.35f,
					ya, yb, za, zb);
			}

			int rx = tex_x(left_u, (int)d, col);

			// Right.
			if (visible(rx, sy)) {
				emit_skin_voxel(t, rx, sy,
					x1 - thick * 0.35f,
					x1 + thick * 0.65f,
					ya, yb,
					z1 - (col + 1) * sz,
					z1 - col * sz);
			}
		}
	}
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

float view_half_height(const Avatar *a)
{
	float dist = 46.f / std::max(0.1f, a->cam_zoom);
	return dist * std::tan(22.5f * kPi / 180.f);
}

float view_half_width(const Avatar *a)
{
	return view_half_height(a) * ((float)a->width / std::max(1.f, (float)a->height));
}

/* ---------- particles ---------- */
// The particle plane is camera-facing and centred on the avatar. z is measured toward the camera.
float fx_dist(const Avatar *a)
{
	return 46.f / std::max(0.1f, a->cam_zoom);
}

// Half extents of the visible area on a plane that sits z units in front of the avatar centre.
void fx_bounds(const Avatar *a, float z, float &hw, float &hh)
{
	float d = std::max(4.f, fx_dist(a) - z);
	hh = d * kTanHalfFov;
	hw = hh * ((float)a->width / std::max(1.f, (float)a->height));
}

void clear_fx_textures(Avatar *a)
{
	for (auto &frames : a->fx_textures) {
		for (gs_texture_t *tex : frames)
			if (tex) gs_texture_destroy(tex);
		frames.clear();
	}
	a->fx_ready = false;
}

typedef std::vector<std::pair<char, uint32_t>> Palette;

gs_texture_t *make_sprite_texture(const std::vector<std::string> &rows, const Palette &pal)
{
	const uint32_t h = (uint32_t)rows.size();
	const uint32_t w = (uint32_t)rows[0].size();
	std::vector<uint8_t> px((size_t)w * h * 4, 0);
	for (uint32_t y = 0; y < h; ++y) {
		for (uint32_t x = 0; x < w; ++x) {
			for (const auto &e : pal) {
				if (e.first != rows[y][x]) continue;
				uint8_t *o = &px[((size_t)y * w + x) * 4];
				o[0] = (uint8_t)((e.second >> 16) & 0xFF);
				o[1] = (uint8_t)((e.second >> 8) & 0xFF);
				o[2] = (uint8_t)(e.second & 0xFF);
				o[3] = (uint8_t)((e.second >> 24) & 0xFF);
			}
		}
	}
	const uint8_t *data = px.data();
	return gs_texture_create(w, h, GS_RGBA, 1, &data, 0);
}

// Pixel-art stand-ins used when the Minecraft particle folder is not set (or a file is missing).
gs_texture_t *make_fallback_sprite(int type)
{
	switch (type) {
	case 2:
		// Snowflake fallback (used only if spell_0.png / glow_1.png are missing).
		return make_sprite_texture({".w.", "www", ".w."}, {{'w', 0xFFFFFFFF}});
	case 3:
		return make_sprite_texture({".pp.", "pPPp", "pPPp", ".pp."},
					   {{'p', 0xFFF3A9C6}, {'P', 0xFFFFD6E6}});
	case 4:
		return make_sprite_texture({"...w...", "..www..", ".wwdww.", "wwwdwww", ".wwdww.", "..wdw..", "...d..."},
					   {{'w', 0xFFDDDDDD}, {'d', 0xFFA0A0A0}});
	case 5:
		return make_sprite_texture({"...yo...", "..yooo..", "..oooo..", ".ooyyoo.", ".oyyyyo.", ".oyyyyo.",
					    "..oyyo..", "...oo..."},
					   {{'o', 0xFFFF7A00}, {'y', 0xFFFFD84A}});
	case 6:
		return make_sprite_texture({".....", "..a..", ".aWa.", "..a..", "....."},
					   {{'a', 0x80D9FF4D}, {'W', 0xFFF4FFB0}});
	case 7:
		return make_sprite_texture({"..XXXX..", ".X....X.", "X..w...X", "X.w....X", "X......X", "X......X",
					    ".X....X.", "..XXXX.."},
					   {{'X', 0xFFBFE8FF}, {'w', 0xFFFFFFFF}});
	case 8:
		return make_sprite_texture({".w.", "www", ".w."}, {{'w', 0xFFFFFFFF}});
	case 9:
		return make_sprite_texture({".XX.XX.", "XwrXrrX", "XrrrrrX", ".XrrrX.", "..XrX..", "...X..."},
					   {{'X', 0xFF5A0A14}, {'r', 0xFFE02438}, {'w', 0xFFFF9AA8}});
	case 10:
		return make_sprite_texture({"..w..", ".www.", "wwYww", ".www.", "..w.."},
					   {{'w', 0xFFFFFBE0}, {'Y', 0xFFFFE066}});
	case 11:
		// Rune glyph fallback (used only if no sga_*.png files are found).
		return make_sprite_texture({"..w..", ".w.w.", "w...w", ".www.", "w...w"},
					   {{'w', 0xFFD8B0FF}});
	default:
		return nullptr;
	}
}

void load_fx_textures(Avatar *a, const std::string &directory)
{
	clear_fx_textures(a);
	a->particle_dir = directory;

	auto try_file = [&](int effect, const std::string &name) -> bool {
		if (directory.empty()) return false;
		std::string path = directory;
		if (path.back() != '/' && path.back() != '\\') path += '/';
		path += name + ".png";
		gs_texture_t *tex = gs_texture_create_from_file(path.c_str());
		if (!tex) return false;
		a->fx_textures[effect].push_back(tex);
		return true;
	};
	auto try_seq = [&](int effect, const std::string &prefix, int count) {
		for (int i = 0; i < count; ++i) try_file(effect, prefix + std::to_string(i));
	};

	// Snow (2) uses the Minecraft particle sprites when available.
	try_file(2, "spell_0");
	try_file(2, "glow_1");

	// Rain (1) remains procedural.
	try_seq(3, "cherry_", 12);
	try_seq(4, "leaf_", 12);
	if (a->fx_textures[4].empty()) try_seq(4, "tinted_leaf_", 12);
	if (a->fx_textures[4].empty()) try_seq(4, "pale_oak_", 12);
	if (!try_file(5, "lava")) try_file(5, "flame");
	try_file(6, "firefly");
	try_file(7, "bubble");
	try_seq(8, "spark_", 8);
	try_file(9, "heart");
	try_seq(10, "glitter_", 8);

	// Enchanting glyphs (11): sga_a.png .. sga_z.png
	for (char c = 'a'; c <= 'z'; ++c) {
		std::string name = "sga_";
		name += c;
		try_file(11, name);
	}

	for (int type = 2; type < kFxCount; ++type) {
		if (!a->fx_textures[type].empty()) continue;
		gs_texture_t *tex = make_fallback_sprite(type);
		if (tex) a->fx_textures[type].push_back(tex);
	}
	a->fx_ready = true;
}

int fx_base_count(int type)
{
	static const int n[kFxCount] = {0, 220, 160, 55, 45, 60, 26, 34, 80, 16, 45, 32};
	return n[type];
}

// How wide the sprite is in avatar units (1 unit = 1 skin pixel), before the Size slider.
float fx_nominal_width(int type)
{
	static const float w[kFxCount] = {0.f, 0.5f, 1.6f, 2.6f, 3.0f, 2.2f, 1.8f, 1.8f, 2.2f, 4.0f, 2.4f, 3.0f};
	return w[type];
}

vec4 fx_tint(int type, int ci)
{
	static const float leaves[4][3] = {{0.92f, 0.5f, 0.12f}, {0.8f, 0.22f, 0.1f}, {0.95f, 0.75f, 0.2f}, {0.55f, 0.33f, 0.14f}};
	static const float confetti[6][3] = {{1.f, 0.3f, 0.35f}, {1.f, 0.85f, 0.2f}, {0.3f, 0.65f, 1.f},
					     {0.4f, 0.9f, 0.5f}, {0.85f, 0.45f, 1.f}, {1.f, 0.6f, 0.2f}};
	static const float sparkle[2][3] = {{1.f, 1.f, 0.92f}, {1.f, 0.92f, 0.55f}};
	vec4 v;
	vec4_set(&v, 1.f, 1.f, 1.f, 1.f);
	if (type == 2) vec4_set(&v, 0.92f, 0.96f, 1.f, 1.f);
	else if (type == 4) vec4_set(&v, leaves[ci % 4][0], leaves[ci % 4][1], leaves[ci % 4][2], 1.f);
	else if (type == 8) vec4_set(&v, confetti[ci % 6][0], confetti[ci % 6][1], confetti[ci % 6][2], 1.f);
	else if (type == 10) vec4_set(&v, sparkle[ci % 2][0], sparkle[ci % 2][1], sparkle[ci % 2][2], 1.f);
	else if (type == 11) vec4_set(&v, 0.78f, 0.62f, 1.f, 1.f);
	return v;
}

void fx_spawn(Avatar *a, Particle &p, bool initial)
{
	const int ty = a->fx_type;
	const float zmax = std::min(10.f, fx_dist(a) * 0.5f);
	p.seed = rnd(0.f, 100.f);
	p.ci = (int)rnd(0.f, 5.99f);
	p.life = p.maxlife = 1e9f;
	p.vx = p.vy = p.vz = 0.f;
	p.size = rnd(0.8f, 1.2f);
	p.rot = 0.f;
	p.spin = 0.f;
	p.z = rnd(-14.f, zmax);
	float hw, hh;
	fx_bounds(a, p.z, hw, hh);
	p.x = rnd(-hw, hw);
	auto top = [&]() { return initial ? rnd(-hh, hh) : hh + 6.f; };
	switch (ty) {
	case 1: p.y = top(); p.vy = -rnd(110.f, 150.f); break;
	case 2: p.y = top(); p.vy = -rnd(10.f, 18.f); p.spin = rnd(-1.f, 1.f); break;
	case 3: p.y = top(); p.vy = -rnd(5.f, 9.f); p.spin = rnd(-1.5f, 1.5f); break;
	case 4: p.y = top(); p.vy = -rnd(7.f, 12.f); p.spin = rnd(-2.5f, 2.5f); break;
	case 5:
		p.y = initial ? rnd(-hh, hh) : rnd(-hh, -hh * 0.4f);
		p.vy = rnd(8.f, 16.f);
		p.life = p.maxlife = rnd(1.6f, 3.4f);
		if (initial) p.life *= rnd(0.1f, 1.f);
		break;
	case 6: p.y = rnd(-hh * 0.8f, hh * 0.8f); break;
	case 7:
		p.y = initial ? rnd(-hh, hh) : -hh - 2.f;
		p.vy = rnd(4.f, 8.f);
		p.life = p.maxlife = rnd(4.f, 8.f);
		if (initial) p.life *= rnd(0.1f, 1.f);
		break;
	case 8: p.y = top(); p.vy = -rnd(14.f, 24.f); p.spin = rnd(-6.f, 6.f); break;
	case 9:
		p.y = initial ? rnd(-hh, hh) : rnd(-hh, hh * 0.4f);
		p.vy = rnd(5.f, 9.f);
		p.life = p.maxlife = rnd(2.4f, 3.6f);
		if (initial) p.life *= rnd(0.05f, 1.f);
		break;
	case 10:
		p.y = rnd(-hh, hh);
		p.vy = rnd(0.5f, 2.f);
		p.life = p.maxlife = rnd(1.0f, 2.2f);
		if (initial) p.life *= rnd(0.05f, 1.f);
		break;
	case 11:
		p.y = initial ? rnd(-hh, hh) : rnd(-hh, -hh * 0.3f);
		p.vy = rnd(2.f, 5.f);
		p.spin = rnd(-0.8f, 0.8f);
		p.life = p.maxlife = rnd(2.0f, 4.0f);
		if (initial) p.life *= rnd(0.1f, 1.f);
		break;
	default: break;
	}
}

void fx_update(Avatar *a, float dt)
{
	int want = a->fx_type == 0 ? 0 : (int)(fx_base_count(a->fx_type) * a->fx_density);
	if (a->fx_type != a->fx_active || want != a->fx_active_count) {
		a->fx_active = a->fx_type;
		a->fx_active_count = want;
		a->particles.assign((size_t)want, Particle{});
		for (Particle &p : a->particles) fx_spawn(a, p, true);
	}
	const float d = dt * a->fx_speed;
	const float w = a->fx_wind;
	const float t = a->t;
	for (Particle &p : a->particles) {
		float hw, hh;
		fx_bounds(a, p.z, hw, hh);
		p.rot += p.spin * d;
		switch (a->fx_type) {
		case 1:
			p.vx = w * 32.f;
			p.y += p.vy * d;
			p.x += p.vx * d;
			if (p.y < -hh - 8.f) fx_spawn(a, p, false);
			break;
		case 2:
			p.y += p.vy * d;
			p.x += (std::sin(t * 1.1f + p.seed) * 3.f + w * 12.f) * d;
			p.z += std::cos(t * 0.7f + p.seed) * 0.8f * d;
			if (p.y < -hh - 2.f) fx_spawn(a, p, false);
			break;
		case 3:
		case 4:
			p.y += p.vy * d;
			p.x += (std::sin(t * 1.7f + p.seed) * 5.f + w * 12.f) * d;
			if (p.y < -hh - 3.f) fx_spawn(a, p, false);
			break;
		case 5:
			p.life -= d;
			p.y += p.vy * d;
			p.vy *= 1.f - 0.15f * d;
			p.x += (std::sin(t * 3.f + p.seed) * 3.f + w * 8.f) * d;
			if (p.life <= 0.f) fx_spawn(a, p, false);
			break;
		case 6:
			p.x += (nz(t * 0.7f, p.seed) * 5.f + w * 3.f) * d;
			p.y += nz(t * 0.6f, p.seed + 9.f) * 4.f * d;
			p.y = std::clamp(p.y, -hh * 0.9f, hh * 0.9f);
			break;
		case 7:
			p.life -= d;
			p.y += p.vy * d;
			p.x += (std::sin(t * 1.9f + p.seed) * 2.f + w * 5.f) * d;
			if (p.life <= 0.f) fx_spawn(a, p, false);
			break;
		case 8:
			p.y += p.vy * d;
			p.x += (std::sin(t * 2.2f + p.seed) * 4.f + w * 12.f) * d;
			if (p.y < -hh - 3.f) fx_spawn(a, p, false);
			break;
		case 9:
			p.life -= d;
			p.y += p.vy * d;
			p.x += (std::sin(t * 2.f + p.seed) * 1.6f + w * 4.f) * d;
			if (p.life <= 0.f) fx_spawn(a, p, false);
			break;
		case 10:
			p.life -= d;
			p.y += p.vy * d;
			if (p.life <= 0.f) fx_spawn(a, p, false);
			break;
		case 11:
			p.life -= d;
			p.y += p.vy * d;
			p.x += (std::sin(t * 1.3f + p.seed) * 1.5f + w * 3.f) * d;
			if (p.life <= 0.f) fx_spawn(a, p, false);
			break;
		default: break;
		}
		if (p.x > hw + 2.f) p.x = -hw - 2.f;
		if (p.x < -hw - 2.f) p.x = hw + 2.f;
	}
}

// Size multiplier and opacity over a particle's life.
void fx_look(const Avatar *a, const Particle &p, float &scale, float &alpha)
{
	const float f = p.maxlife > 1e8f ? 1.f : std::clamp(p.life / p.maxlife, 0.f, 1.f);
	const float age = 1.f - f;
	scale = 1.f;
	alpha = 1.f;
	switch (a->fx_type) {
	case 5:
		scale = 0.35f + 0.65f * f;
		alpha = std::min(1.f, f * 3.f);
		break;
	case 6:
		alpha = 0.15f + 0.85f * (0.5f + 0.5f * std::sin(a->t * 2.2f + p.seed));
		scale = 0.85f + 0.15f * std::sin(a->t * 3.1f + p.seed);
		break;
	case 7:
		alpha = std::min(1.f, f * 6.f) * std::min(1.f, age * 8.f + 0.25f);
		break;
	case 9:
		alpha = std::min(std::min(1.f, age * 6.f), std::min(1.f, f * 3.f));
		scale = 0.6f + 0.4f * std::min(1.f, age * 5.f);
		break;
	case 10: {
		float env = std::sin(kPi * age);
		scale = 0.5f + 0.5f * env * (0.65f + 0.35f * std::sin(a->t * 12.f + p.seed));
		alpha = std::min(1.f, env * 2.f);
		break;
	}
	case 11:
		alpha = std::min(std::min(1.f, age * 4.f), std::min(1.f, f * 3.f));
		break;
	default: break;
	}
}

void solid_quad(gs_eparam_t *cp, const vec4 &col, float cx, float cy, float cz, float w, float h, float rot)
{
	const float c = std::cos(rot), s = std::sin(rot);
	auto pt = [&](float x, float y) -> V3 { return {cx + x * c - y * s, cy + x * s + y * c, cz}; };
	V3 p0 = pt(-w * 0.5f, h * 0.5f), p1 = pt(w * 0.5f, h * 0.5f);
	V3 p2 = pt(w * 0.5f, -h * 0.5f), p3 = pt(-w * 0.5f, -h * 0.5f);
	gs_effect_set_vec4(cp, &col);
	gs_effect_update_params(gs_get_effect());
	gs_render_start(true);
	gs_vertex3f(p0.x, p0.y, p0.z);
	gs_vertex3f(p1.x, p1.y, p1.z);
	gs_vertex3f(p2.x, p2.y, p2.z);
	gs_vertex3f(p0.x, p0.y, p0.z);
	gs_vertex3f(p2.x, p2.y, p2.z);
	gs_vertex3f(p3.x, p3.y, p3.z);
	gs_vertbuffer_t *vb = gs_render_save();
	if (vb) {
		gs_load_vertexbuffer(vb);
		gs_draw(GS_TRIS, 0, 0);
		gs_vertexbuffer_destroy(vb);
	}
}

void textured_quad(float cx, float cy, float cz, float w, float h, float rot)
{
	const float c = std::cos(rot), s = std::sin(rot);
	auto pt = [&](float x, float y) -> V3 { return {cx + x * c - y * s, cy + x * s + y * c, cz}; };
	V3 p0 = pt(-w * 0.5f, h * 0.5f), p1 = pt(w * 0.5f, h * 0.5f);
	V3 p2 = pt(w * 0.5f, -h * 0.5f), p3 = pt(-w * 0.5f, -h * 0.5f);
	gs_render_start(true);
	gs_texcoord(0.f, 0.f, 0); gs_vertex3f(p0.x, p0.y, p0.z);
	gs_texcoord(1.f, 0.f, 0); gs_vertex3f(p1.x, p1.y, p1.z);
	gs_texcoord(1.f, 1.f, 0); gs_vertex3f(p2.x, p2.y, p2.z);
	gs_texcoord(0.f, 0.f, 0); gs_vertex3f(p0.x, p0.y, p0.z);
	gs_texcoord(1.f, 1.f, 0); gs_vertex3f(p2.x, p2.y, p2.z);
	gs_texcoord(0.f, 1.f, 0); gs_vertex3f(p3.x, p3.y, p3.z);
	gs_vertbuffer_t *vb = gs_render_save();
	if (vb) {
		gs_load_vertexbuffer(vb);
		gs_draw(GS_TRIS, 0, 0);
		gs_vertexbuffer_destroy(vb);
	}
}

void fx_draw(Avatar *a, gs_effect_t *def_eff, float zmin = -1e9f, float zmax = 1e9f)
{
	if (a->fx_type <= 0 || a->fx_type >= kFxCount || a->particles.empty()) return;
	const int ty = a->fx_type;
	const float dist = fx_dist(a);
	const float S = a->fx_size;

	// Far-to-near, so transparent edges never hide particles behind them.
	std::vector<const Particle *> order;
	order.reserve(a->particles.size());
	for (const Particle &p : a->particles)
		if (p.z >= zmin && p.z < zmax) order.push_back(&p);
	if (order.empty()) return;
	std::sort(order.begin(), order.end(), [](const Particle *l, const Particle *r) { return l->z < r->z; });

	if (ty == 1) {
		gs_effect_t *solid = obs_get_base_effect(OBS_EFFECT_SOLID);
		gs_eparam_t *cp = gs_effect_get_param_by_name(solid, "color");
		while (gs_effect_loop(solid, "Solid")) {
			for (const Particle *p : order) {
				const float comp = std::max(0.2f, (dist - p->z) / dist);
				const float len = 6.f * p->size * S * comp;
				const float wid = 0.5f * S * comp;
				const float rot = std::atan2(p->vx, -p->vy);
				vec4 col;
				vec4_set(&col, 0.72f, 0.82f, 1.f, 0.38f);
				solid_quad(cp, col, p->x, p->y, p->z, wid, len, rot);
				vec4_set(&col, 0.85f, 0.92f, 1.f, 0.7f);
				const float off = len * 0.3f;
				solid_quad(cp, col, p->x + std::sin(rot) * off, p->y - std::cos(rot) * off, p->z + 0.01f,
					   wid, len * 0.4f, rot);
			}
		}
		return;
	}

	const std::vector<gs_texture_t *> &frames = a->fx_textures[ty];
	if (frames.empty()) return;
	gs_effect_t *eff = a->fx_effect ? a->fx_effect : def_eff;
	gs_eparam_t *img = gs_effect_get_param_by_name(eff, "image");
	gs_eparam_t *tintp = a->fx_effect ? gs_effect_get_param_by_name(eff, "tint") : nullptr;
	const bool animated = ty == 3 || ty == 4 || ty == 10;

	while (gs_effect_loop(eff, "Draw")) {
		for (const Particle *pp : order) {
			const Particle &p = *pp;
			float scale, alpha;
			fx_look(a, p, scale, alpha);
			if (scale <= 0.03f || alpha <= 0.02f) continue;

			size_t fi = animated ? (size_t)std::fabs(p.seed * 7.f + a->t * 9.f) : (size_t)std::fabs(p.seed * 13.f);
			gs_texture_t *tex = frames[fi % frames.size()];
			if (!tex) continue;
			const float tw = (float)gs_texture_get_width(tex);
			const float th = (float)gs_texture_get_height(tex);
			if (tw < 1.f || th < 1.f) continue;

			const float comp = std::max(0.2f, (dist - p.z) / dist);
			const float width = fx_nominal_width(ty) * p.size * S * scale * comp;
			const float height = width * (th / tw);

			gs_effect_set_texture(img, tex);
			if (tintp) {
				vec4 tc = fx_tint(ty, p.ci);
				tc.w = alpha;
				gs_effect_set_vec4(tintp, &tc);
			} else {
				gs_effect_set_next_sampler(img, a->sampler);
			}
			gs_effect_update_params(eff);
			textured_quad(p.x, p.y, p.z, width, height, p.rot);
		}
	}
}

float block_hash(int x, int y, int id)
{
	uint32_t h = ((uint32_t)x * 73856093u) ^ ((uint32_t)y * 19349663u) ^ ((uint32_t)id * 83492791u);
	h ^= h >> 13;
	h *= 1274126177u;
	h ^= h >> 16;
	return (float)(h & 0xFFFF) / 65535.f;
}

gs_texture_t *make_armor_fallback(int slot, int mat)
{
	static const float col[kArmorMatCount][3] = {{0.f, 0.f, 0.f}, {0.62f, 0.62f, 0.68f}, {0.85f, 0.86f, 0.88f},
												 {0.98f, 0.82f, 0.26f}, {0.28f, 0.86f, 0.82f}, {0.30f, 0.26f, 0.31f}};
	std::vector<uint8_t> px((size_t)64 * 32 * 4, 0);
	for (int y = 0; y < 32; ++y) {
		for (int x = 0; x < 64; ++x) {
			bool on = false;
			switch (slot) {
			case 0:
				on = x < 32 && y < 16;
				if (on && x >= 9 && x < 15 && y >= 11 && x != 8 && x != 15) on = false;
				break;
			case 1:
				on = x >= 16 && x < 56 && y >= 16;
				break;
			case 2:
				on = (x >= 16 && x < 40 && y >= 16 && y < 24) || (x < 16 && y >= 16 && y < 28);
				break;
			default:
				on = (x < 16 && y >= 28) || (x >= 8 && x < 12 && y >= 16 && y < 20);
				break;
			}
			if (!on) continue;
			float v = 0.92f + 0.16f * block_hash(x, y, 40 + slot);
			if ((y & 3) == 0) v *= 0.9f;
			uint8_t *o = &px[((size_t)y * 64 + x) * 4];
			o[0] = (uint8_t)(std::clamp(col[mat][0] * v, 0.f, 1.f) * 255.f);
			o[1] = (uint8_t)(std::clamp(col[mat][1] * v, 0.f, 1.f) * 255.f);
			o[2] = (uint8_t)(std::clamp(col[mat][2] * v, 0.f, 1.f) * 255.f);
			o[3] = 255;
		}
	}
	const uint8_t *data = px.data();
	return gs_texture_create(64, 32, GS_RGBA, 1, &data, 0);
}

void load_armor(Avatar *a)
{
	for (int slot = 0; slot < 4; ++slot) {
		if (a->armor_tex[slot]) {
			gs_texture_destroy(a->armor_tex[slot]);
			a->armor_tex[slot] = nullptr;
		}
		const int mat = a->armor_mat[slot];
		if (mat <= 0 || mat >= kArmorMatCount) continue;
		gs_texture_t *tex = nullptr;
		if (!a->armor_dir.empty()) {
			std::string base = a->armor_dir;
			if (base.back() != '/' && base.back() != '\\') base += '/';
			const std::string name = kArmorFiles[mat];
			const std::string layer = slot == 2 ? "2" : "1";
			const std::string sub = slot == 2 ? "humanoid_leggings/" : "humanoid/";
			const std::string paths[5] = {base + name + "_layer_" + layer + ".png",
										  base + "models/armor/" + name + "_layer_" + layer + ".png",
										  base + sub + name + ".png",
										  base + "equipment/" + sub + name + ".png",
										  base + "entity/equipment/" + sub + name + ".png"};
			for (const std::string &pth : paths) {
				tex = gs_texture_create_from_file(pth.c_str());
				if (tex) break;
			}
		}
		if (tex) {
			a->armor_w[slot] = gs_texture_get_width(tex);
			a->armor_h[slot] = gs_texture_get_height(tex);
		} else {
			tex = make_armor_fallback(slot, mat);
			a->armor_w[slot] = 64;
			a->armor_h[slot] = 32;
		}
		a->armor_tex[slot] = tex;
	}
}

float light_shade(const Avatar *a, const vec3 &n)
{
	if (a->light_mode == 0) return 1.f;
	const float az = a->light_angle * kPi / 180.f;
	vec3 l0, l1;
	vec3_set(&l0, 0.3f + std::sin(az) * 0.6f, 1.0f, 0.6f * std::cos(az));
	vec3_set(&l1, -0.5f - std::sin(az) * 0.3f, 0.4f, 0.8f);
	vec3_norm(&l0, &l0);
	vec3_norm(&l1, &l1);
	const float acc = std::max(0.f, vec3_dot(&n, &l0)) + std::max(0.f, vec3_dot(&n, &l1));
	const float amb = a->light_mode == 2 ? 0.2f : 0.4f;
	const float sh = amb + (1.f - amb) * std::min(1.f, acc);
	return 1.f - a->light_strength * (1.f - sh);
}

void clear_held(Avatar *a, int slot)
{
	HeldItem &h = a->held[slot];
	if (h.tex) gs_texture_destroy(h.tex);
	if (h.top) gs_texture_destroy(h.top);
	if (h.bottom) gs_texture_destroy(h.bottom);
	h.tex = h.top = h.bottom = nullptr;
	h.alpha.clear();
	h.w = h.h = h.texh = 0;
	h.mode = 0;
	h.tint[0] = h.tint[1] = h.tint[2] = 1.f;
	h.tint_top = false;
	std::set<gs_texture_t *> released;
	for (auto &kv : h.faceTextures)
		if (kv.second && released.insert(kv.second).second) gs_texture_destroy(kv.second);
	h.faceTextures.clear();
	h.textureVariables.clear();
	h.display.clear();
	h.itemTransform = DisplayTransform{};
	h.hasItemTransform = false;
	h.elements.clear();
	h.is3D = false;
	h.useAvatarSkin = false;
	h.specialKind.clear();
}

static bool ends_with(const std::string &s, const char *suf)
{
	const size_t n = std::strlen(suf);
	return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

static bool is_handheld_item(const std::string &n)
{
	static const char *const suffixes[] = {"_sword", "_pickaxe", "_axe", "_shovel", "_hoe", "_on_a_stick"};
	for (const char *suf : suffixes)
		if (ends_with(n, suf)) return true;
	static const char *const exact[] = {"stick", "blaze_rod", "breeze_rod", "bone", "fishing_rod", "mace", "brush", "crossbow"};
	for (const char *e : exact)
		if (n == e) return true;
	return false;
}

static bool is_biome_green(const std::string &n)
{
	if (n == "grass_block" || n == "short_grass" || n == "tall_grass" || n == "fern" || n == "large_fern" ||
		n == "vine" || n == "lily_pad" || n == "sugar_cane")
		return true;
	if (ends_with(n, "_leaves"))
		return n.find("cherry") == std::string::npos && n.find("azalea") == std::string::npos &&
			   n.find("pale_oak") == std::string::npos;
	return false;
}

static bool read_png(const std::string &path, QImage &out)
{
	QImage img(QString::fromUtf8(path.c_str()));
	if (img.isNull()) return false;
	img = img.convertToFormat(QImage::Format_RGBA8888);
	if (img.isNull()) return false;
	out = img;
	return true;
}

struct HeldDisp { float rx, ry, rz, tx, ty, tz, s; };

static HeldDisp held_disp(int mode, const std::string &n)
{
	// These are the vanilla third-person hand transforms for the items whose
	// models are unusually oriented or whose generated sprite is used as a mesh.
	if (n == "crossbow") return {-90.f, 0.f, -60.f, 2.f, 0.1f, -3.f, 0.9f};
	if (n == "trident") return {0.f, 60.f, 0.f, 11.f, 17.f, -2.f, 1.f};
	if (n == "spyglass") return {0.f, 0.f, 0.f, 0.f, -2.f, 0.f, 1.f};
	if (mode == 4) return {0.f, 90.f, 0.f, 10.f, 6.f, -4.f, 1.f};
	if (mode == 3) return {75.f, 45.f, 0.f, 0.f, 2.5f, 0.f, 0.375f};
	if (mode == 1) {
		if (n == "fishing_rod" || ends_with(n, "_on_a_stick")) return {0.f, 90.f, 55.f, 0.f, 4.f, 2.5f, 0.85f};
		return {0.f, -90.f, 55.f, 0.f, 4.f, 0.5f, 0.85f};
	}
	if (n == "bow") return {-80.f, 260.f, -40.f, -1.f, -2.f, 2.5f, 0.9f};
	return {0.f, 0.f, 0.f, 0.f, 3.f, 1.f, 0.55f};
}

static std::string mc_strip_namespace(std::string s)
{
	if (s.compare(0, 10, "minecraft:") == 0) s.erase(0, 10);
	return s;
}
static bool parse_model_json(HeldItem &h, const std::string &path, const std::string &modelRoot, int depth=0)
{
	if(depth>12) return false;
	std::ifstream f(path, std::ios::binary); if(!f) return false;
	std::ostringstream ss; ss<<f.rdbuf(); const std::string data=ss.str(); if(data.empty()) return false;
	JsonValue root; JsonParser parser(data); if(!parser.parse(root)||root.type!=JsonValue::OBJ) return false;
	const JsonValue *parent=root.get("parent");
	if(parent&&parent->type==JsonValue::STR&&!parent->str.empty()&&parent->str.rfind("builtin/",0)!=0){
		const std::string pp=modelRoot+"/"+mc_strip_namespace(parent->str)+".json";
		if(QFile::exists(QString::fromUtf8(pp.c_str()))) parse_model_json(h,pp,modelRoot,depth+1);
	}
	if(const JsonValue *tx=root.get("textures")) if(tx->type==JsonValue::OBJ){
		for(const auto &kv:tx->obj) {
			if(kv.second.type==JsonValue::STR) h.textureVariables[kv.first]=kv.second.str;
			else if(kv.second.type==JsonValue::OBJ) {
				const JsonValue *sprite=kv.second.get("sprite");
				if(sprite && sprite->type==JsonValue::STR) h.textureVariables[kv.first]=sprite->str;
			}
		}
	}
	if(const JsonValue *dp=root.get("display")) if(dp->type==JsonValue::OBJ){
		for(const auto &kv:dp->obj){if(kv.second.type!=JsonValue::OBJ)continue;DisplayTransform d;
			auto read3=[&](const char *key,float *dst){const JsonValue *v=kv.second.get(key);if(v&&v->type==JsonValue::ARR&&v->arr.size()==3)for(int i=0;i<3;i++)if(v->arr[i].type==JsonValue::NUM)dst[i]=(float)v->arr[i].n;};
			read3("rotation",d.rotation);read3("translation",d.translation);read3("scale",d.scale);h.display[kv.first]=d;}
	}
	if(const JsonValue *els=root.get("elements")) if(els->type==JsonValue::ARR){
		h.elements.clear();
		for(const JsonValue &v:els->arr){if(v.type!=JsonValue::OBJ)continue;ModelElement e;
			auto read3=[&](const char *key,float *dst){const JsonValue *a=v.get(key);if(a&&a->type==JsonValue::ARR&&a->arr.size()==3)for(int i=0;i<3;i++)if(a->arr[i].type==JsonValue::NUM)dst[i]=(float)a->arr[i].n;};
			read3("from",e.from);read3("to",e.to);
			if(const JsonValue *r=v.get("rotation")){e.hasRotation=true;const JsonValue *o=r->get("origin");if(o&&o->type==JsonValue::ARR&&o->arr.size()==3)for(int i=0;i<3;i++)if(o->arr[i].type==JsonValue::NUM)e.rotOrigin[i]=(float)o->arr[i].n;
				std::string axis=r->string("axis","y");if(!axis.empty())e.rotAxis=axis[0];e.rotAngle=(float)r->number("angle",0);}
			const JsonValue *faces=v.get("faces");if(faces&&faces->type==JsonValue::OBJ)for(const auto &fk:faces->obj){if(fk.second.type!=JsonValue::OBJ)continue;ModelFace face;face.texture=fk.second.string("texture","");face.rotation=(int)fk.second.number("rotation",0);const JsonValue *uv=fk.second.get("uv");if(uv&&uv->type==JsonValue::ARR&&uv->arr.size()==4){face.explicitUV=true;for(int i=0;i<4;i++)if(uv->arr[i].type==JsonValue::NUM)face.uv[i]=(float)uv->arr[i].n;}e.faces[fk.first]=face;}
			h.elements.push_back(std::move(e));}
	}
	h.is3D=!h.elements.empty();return h.is3D;
}
static gs_texture_t *model_texture(HeldItem &h,const std::string &ref,const std::string &root,int depth=0)
{
	if(ref.empty()||depth>10)return nullptr;
	if(ref[0]=='#'){const std::string key=ref.substr(1);auto c=h.faceTextures.find("var:"+key);if(c!=h.faceTextures.end())return c->second;auto i=h.textureVariables.find(key);if(i==h.textureVariables.end())return nullptr;gs_texture_t *t=model_texture(h,i->second,root,depth+1);h.faceTextures["var:"+key]=t;return t;}
	const std::string base=mc_strip_namespace(ref);auto c=h.faceTextures.find("path:"+base);if(c!=h.faceTextures.end())return c->second;
	const std::string paths[]={root+"/"+base+".png",root+"/textures/"+base+".png",root+"/item/"+base+".png",root+"/block/"+base+".png"};
	for(const std::string &p:paths)if(QFile::exists(QString::fromUtf8(p.c_str()))){gs_texture_t *t=gs_texture_create_from_file(p.c_str());if(t){h.faceTextures["path:"+base]=t;return t;}}
	return nullptr;
}


static std::string model_id_path(std::string id)
{
	id = mc_strip_namespace(id);
	while (!id.empty() && id[0] == '/') id.erase(id.begin());
	return id;
}

static void add_model_box(HeldItem &h, const float from[3], const float to[3],
                          const std::string &texture, float uvScale,
                          const float uvRects[6][4] = nullptr)
{
	ModelElement e;
	for (int i = 0; i < 3; ++i) { e.from[i] = from[i]; e.to[i] = to[i]; }
	static const char *sides[6] = {"north", "south", "east", "west", "up", "down"};
	for (int i = 0; i < 6; ++i) {
		ModelFace f;
		f.texture = texture;
		f.uvScale = uvScale;
		f.explicitUV = true;
		if (uvRects) {
			for (int j = 0; j < 4; ++j) f.uv[j] = uvRects[i][j];
		} else {
			f.uv[0] = 0.f; f.uv[1] = 0.f; f.uv[2] = uvScale; f.uv[3] = uvScale;
		}
		e.faces[sides[i]] = f;
	}
	h.elements.push_back(std::move(e));
	h.is3D = true;
}

static void make_player_head_model(HeldItem &h)
{
	h.elements.clear();
	h.useAvatarSkin = true;
	h.specialKind = "player_head";
	h.textureVariables.clear();
	h.faceTextures.clear();

	ModelElement e;
	e.from[0] = 4.f;  e.from[1] = 0.f; e.from[2] = 4.f;
	e.to[0]   = 12.f; e.to[1]   = 8.f; e.to[2]   = 12.f;

	const char *sides[6] = {"north", "south", "east", "west", "up", "down"};
	const float uv[6][4] = {
		{ 8.f, 8.f, 16.f, 16.f}, {24.f, 8.f, 32.f, 16.f},
		{ 0.f, 8.f,  8.f, 16.f}, {16.f, 8.f, 24.f, 16.f},
		{ 8.f, 0.f, 16.f,  8.f}, {16.f, 0.f, 24.f,  8.f}
	};
	for (int i = 0; i < 6; ++i) {
		ModelFace f;
		f.texture    = "#avatar_skin";
		f.uvScale    = 64.f;
		f.explicitUV = true;
		for (int j = 0; j < 4; ++j) f.uv[j] = uv[i][j];
		e.faces[sides[i]] = f;
	}
	h.elements.push_back(std::move(e));
	h.mode = 5;
	h.is3D = true;
}

static void make_chest_model(HeldItem &h, const std::string &texture)
{
	h.elements.clear();
	h.specialKind = "chest";
	h.textureVariables["chest"] = texture;
	const float bodyFrom[3] = {1.f, 0.f, 1.f}, bodyTo[3] = {15.f, 10.f, 15.f};
	const float bodyUV[6][4] = {
		{14,19,28,29}, {28,19,42,29}, {0,19,14,29},
		{42,19,56,29}, {14,29,28,43}, {28,29,42,43}
	};
	add_model_box(h, bodyFrom, bodyTo, "#chest", 64.f, bodyUV);
	const float lidFrom[3] = {1.f, 10.f, 1.f}, lidTo[3] = {15.f, 14.f, 15.f};
	const float lidUV[6][4] = {
		{14,14,28,19}, {28,14,42,19}, {0,14,14,19},
		{42,14,56,19}, {14,0,28,14}, {28,0,42,14}
	};
	add_model_box(h, lidFrom, lidTo, "#chest", 64.f, lidUV);
	h.mode = 5;
}

static void make_trident_model(HeldItem &h)
{
	h.elements.clear();
	h.specialKind = "trident";
	h.textureVariables["trident"] = "minecraft:entity/trident";
	const float shaftFrom[3] = {7.5f, 0.f, 7.5f}, shaftTo[3] = {8.5f, 15.f, 8.5f};
	add_model_box(h, shaftFrom, shaftTo, "#trident", 32.f);
	const float guardFrom[3] = {3.f, 13.f, 7.f}, guardTo[3] = {13.f, 14.f, 9.f};
	add_model_box(h, guardFrom, guardTo, "#trident", 32.f);
	const float leftFrom[3] = {3.f, 12.f, 7.f}, leftTo[3] = {4.f, 16.f, 9.f};
	add_model_box(h, leftFrom, leftTo, "#trident", 32.f);
	const float rightFrom[3] = {12.f, 12.f, 7.f}, rightTo[3] = {13.f, 16.f, 9.f};
	add_model_box(h, rightFrom, rightTo, "#trident", 32.f);
	h.mode = 5;
}

static bool resolve_item_model_node(HeldItem &h, const JsonValue &node,
                                    const std::string &root, int depth = 0)
{
	if (depth > 16 || node.type != JsonValue::OBJ) return false;
	if (const JsonValue *tr = node.get("transformation")) {
		if (tr->type == JsonValue::OBJ) {
			auto read3 = [&](const char *key, float *dst) {
				const JsonValue *v = tr->get(key);
				if (v && v->type == JsonValue::ARR && v->arr.size() == 3)
					for (int i = 0; i < 3; ++i)
						if (v->arr[i].type == JsonValue::NUM) dst[i] = (float)v->arr[i].n;
			};
			read3("rotation", h.itemTransform.rotation);
			read3("translation", h.itemTransform.translation);
			read3("scale", h.itemTransform.scale);
			h.hasItemTransform = true;
		}
	}
	std::string type = model_id_path(node.string("type"));
	if (type == "model") {
		const std::string model = node.string("model");
		if (model.empty()) return false;
		const std::string path = root + "/models/" + model_id_path(model) + ".json";
		return QFile::exists(QString::fromUtf8(path.c_str())) &&
		       parse_model_json(h, path, root + "/models");
	}
	if (type == "composite") {
		const JsonValue *models = node.get("models");
		if (!models || models->type != JsonValue::ARR) return false;
		bool any = false;
		for (const JsonValue &child : models->arr) {
			HeldItem part;
			if (!resolve_item_model_node(part, child, root, depth + 1)) continue;
			h.elements.insert(h.elements.end(), part.elements.begin(), part.elements.end());
			h.textureVariables.insert(part.textureVariables.begin(), part.textureVariables.end());
			h.display.insert(part.display.begin(), part.display.end());
			if (part.hasItemTransform) {
				h.itemTransform = part.itemTransform;
				h.hasItemTransform = true;
			}
			any = true;
		}
		h.is3D = any;
		return any;
	}
	if (type == "select" || type == "range_dispatch") {
		const JsonValue *fallback = node.get("fallback");
		if (fallback && resolve_item_model_node(h, *fallback, root, depth + 1)) return true;
		const JsonValue *cases = node.get("cases");
		if (cases && cases->type == JsonValue::ARR) {
			for (const JsonValue &entry : cases->arr) {
				const JsonValue *child = entry.get("model");
				if (child && resolve_item_model_node(h, *child, root, depth + 1)) return true;
			}
		}
		const JsonValue *entries = node.get("entries");
		if (entries && entries->type == JsonValue::ARR) {
			for (const JsonValue &entry : entries->arr) {
				const JsonValue *child = entry.get("model");
				if (child && resolve_item_model_node(h, *child, root, depth + 1)) return true;
			}
		}
		return false;
	}
	if (type == "condition") {
		const JsonValue *child = node.get("on_false");
		if (!child) child = node.get("on_true");
		return child && resolve_item_model_node(h, *child, root, depth + 1);
	}
	if (type == "empty") return false;
	if (type == "special") {
		const JsonValue *special = node.get("model");
		if (!special || special->type != JsonValue::OBJ) return false;
		const std::string specialType = model_id_path(special->string("type"));
		const std::string base = node.string("base");
		if (!base.empty()) {
			const std::string basePath = root + "/models/" + model_id_path(base) + ".json";
			if (QFile::exists(QString::fromUtf8(basePath.c_str())))
				parse_model_json(h, basePath, root + "/models");
		}
		if (specialType == "player_head") {
			make_player_head_model(h);
			return true;
		}
		if (specialType == "head") {
			const std::string kind = special->string("kind", "skeleton");
			std::string tex = special->string("texture");
			if (tex.empty()) {
				if (kind == "wither_skeleton") tex = "entity/wither_skeleton/wither_skeleton";
				else if (kind == "zombie") tex = "entity/zombie/zombie";
				else if (kind == "creeper") tex = "entity/creeper/creeper";
				else if (kind == "piglin") tex = "entity/piglin/piglin";
				else if (kind == "dragon") tex = "entity/enderdragon/dragon";
				else tex = "entity/skeleton/skeleton";
			} else {
				tex = mc_strip_namespace(tex);
				if (tex.rfind("entity/", 0) != 0) tex = "entity/" + tex;
			}
			h.textureVariables["head"] = "minecraft:" + tex;
			const float from[3] = {4.f, 0.f, 4.f}, to[3] = {12.f, 8.f, 12.f};
			const float uv[6][4] = {
				{8,8,16,16}, {24,8,32,16}, {0,8,8,16},
				{16,8,24,16}, {8,0,16,8}, {16,0,24,8}
			};
			add_model_box(h, from, to, "#head", 64.f, uv);
			h.mode = 5;
			return true;
		}
		if (specialType == "chest") {
			std::string tex = mc_strip_namespace(special->string("texture", "normal"));
			if (tex.rfind("entity/chest/", 0) != 0) {
				if (tex.rfind("chest/", 0) == 0) tex = "entity/" + tex;
				else tex = "entity/chest/" + tex;
			}
			tex = "minecraft:" + tex;
			make_chest_model(h, tex);
			return true;
		}
		if (specialType == "trident") {
			make_trident_model(h);
			return true;
		}
		// Crossbows and spyglasses use Minecraft's special-item renderer, but
		// their item definitions still provide a vanilla base model. Keep that
		// downloaded geometry and its display transform instead of falling back
		// to a flat inventory sprite.
		if (specialType == "crossbow" || specialType == "spyglass") {
			h.specialKind = specialType;
			h.mode = 5;
			return !h.elements.empty();
		}
		return !h.elements.empty();
	}
	return false;
}

static bool load_item_definition(HeldItem &h, const std::string &root)
{
	const std::string path = root + "/items/" + model_id_path(h.name) + ".json";
	std::ifstream f(path, std::ios::binary);
	if (!f) return false;
	std::ostringstream ss;
	ss << f.rdbuf();
	const std::string data = ss.str();
	JsonValue def;
	JsonParser parser(data);
	if (!parser.parse(def)) return false;
	const JsonValue *model = def.get("model");
	if (!model) return false;
	h.elements.clear();
	h.textureVariables.clear();
	h.display.clear();
	h.is3D = false;
	if (!resolve_item_model_node(h, *model, root)) return false;
	if (h.is3D) h.mode = 5;
	return h.is3D;
}

void load_held(Avatar *a, int slot)
{
	clear_held(a, slot);
	HeldItem &h = a->held[slot];
	if (h.name.empty() || a->item_dir.empty()) return;

	if (load_item_definition(h, a->item_dir)) {
		// A parsed item definition is not enough to guarantee that it can be
		// drawn: some modern item definitions resolve to models whose texture
		// references are unsupported or absent from the downloaded asset tree.
		// Only keep the 3D path if at least one face can actually bind a texture;
		// otherwise continue into the legacy texture fallback below.
		bool hasRenderableFace = false;
		for (const ModelElement &el : h.elements) {
			for (const auto &fk : el.faces) {
				if (fk.second.texture == "#avatar_skin" ||
				    model_texture(h, fk.second.texture, a->item_dir)) {
					hasRenderableFace = true;
					break;
				}
			}
			if (hasRenderableFace) break;
		}
		if (hasRenderableFace) return;
		for (auto &kv : h.faceTextures)
			if (kv.second) gs_texture_destroy(kv.second);
		h.faceTextures.clear();
		h.elements.clear();
		h.textureVariables.clear();
		h.display.clear();
		h.itemTransform = DisplayTransform{};
		h.hasItemTransform = false;
		h.is3D = false;
		h.mode = 0;
		h.specialKind.clear();
		h.useAvatarSkin = false;
	}

	static const std::map<std::string, std::string> models = {
		{"trident", "item/trident_in_hand"}, {"spyglass", "item/spyglass_in_hand"},
		{"crossbow", "item/crossbow_standby"}, {"bow", "item/bow"},
		{"chest", "block/chest"}, {"trapped_chest", "block/trapped_chest"},
		{"ender_chest", "block/ender_chest"}
	};
	auto modelIt=models.find(h.name);
	if(modelIt!=models.end()){
		const std::string modelPath=a->item_dir+"/models/"+modelIt->second+".json";
		if(QFile::exists(QString::fromUtf8(modelPath.c_str())) && parse_model_json(h,modelPath,a->item_dir+"/models")) {h.mode=5;return;}
	}
	if (h.name == "player_head") {
		make_player_head_model(h);
		return;
	}

	std::string base = a->item_dir;
	if (base.back() != '/' && base.back() != '\\') base += '/';
	const std::string n = h.name;

	if (n == "crossbow") {
		QImage crossbowImage;
		const std::string crossbowPath = first_existing({base + "item/crossbow_standby.png",
			base + "textures/item/crossbow_standby.png", base + "item/crossbow.png",
			base + "textures/item/crossbow.png"}, crossbowImage);
		if (!crossbowPath.empty()) {
			h.tex = gs_texture_create_from_file(crossbowPath.c_str());
			if (h.tex) {
				h.w = crossbowImage.width();
				h.h = std::min(crossbowImage.height(), crossbowImage.width());
				h.texh = crossbowImage.height();
				h.alpha.assign((size_t)h.w * h.h, 0);
				for (int y = 0; y < h.h; ++y)
					for (int x = 0; x < h.w; ++x)
						h.alpha[(size_t)y * h.w + x] = crossbowImage.constScanLine(y)[(size_t)x * 4 + 3];
				h.mode = 1;
				h.specialKind = "crossbow";
				return;
			}
		}
	}

	if (n == "shield") {
		const std::string shield_paths[] = {base + "entity/shield_base_nopattern.png", base + "entity/shield/shield_base_nopattern.png",
											base + "textures/entity/shield_base_nopattern.png",
											base + "textures/entity/shield/shield_base_nopattern.png"};
		for (const std::string &sp : shield_paths) {
			gs_texture_t *st = gs_texture_create_from_file(sp.c_str());
			if (!st) continue;
			h.tex = st;
			h.w = (int)gs_texture_get_width(st);
			h.h = (int)gs_texture_get_height(st);
			h.texh = h.h;
			h.mode = 4;
			return;
		}
		obs_log(LOG_INFO, "[skin-avatar] no shield texture found (needs textures/entity/shield_base_nopattern.png)");
		return;
	}

	auto first_existing = [&](const std::vector<std::string> &paths, QImage &img) -> std::string {
		for (const std::string &p : paths)
			if (read_png(p, img)) return p;
		return std::string();
	};

	QImage img;
	std::string path = first_existing({base + "item/" + n + ".png", base + "textures/item/" + n + ".png",
									   base + "item/" + n + "_00.png", base + n + ".png"}, img);
	bool from_block = false;
	if (path.empty()) {
		path = first_existing({base + "block/" + n + ".png", base + "textures/block/" + n + ".png",
							   base + "block/" + n + "_side.png", base + "block/" + n + "_front.png",
							   base + "block/" + n + "_top.png"}, img);
		from_block = !path.empty();
	}
	if (path.empty()) {
		obs_log(LOG_INFO, "[skin-avatar] no texture found for held item '%s'", n.c_str());
		return;
	}

	bool opaque = true;
	for (int y = 0; y < img.height() && opaque; ++y)
		for (int x = 0; x < img.width(); ++x)
			if (img.constScanLine(y)[(size_t)x * 4 + 3] < 250) {
				opaque = false;
				break;
			}

	const bool green = is_biome_green(n);
	if (green) {
		h.tint[0] = 0.47f; h.tint[1] = 0.74f; h.tint[2] = 0.27f;
	}

	if (from_block && opaque) {
		std::string side = path, top, bottom;
		QImage tmp;
		top = first_existing({base + "block/" + n + "_top.png", base + "textures/block/" + n + "_top.png"}, tmp);
		bottom = first_existing({base + "block/" + n + "_bottom.png", base + "textures/block/" + n + "_bottom.png"}, tmp);
		if (n == "grass_block") {
			side = first_existing({base + "block/grass_block_side.png", base + "textures/block/grass_block_side.png"}, tmp);
			bottom = first_existing({base + "block/dirt.png", base + "textures/block/dirt.png"}, tmp);
			if (side.empty()) side = path;
			h.tint[0] = h.tint[1] = h.tint[2] = 1.f;
			h.tint_top = true;
		}
		if (top.empty()) top = side;
		if (bottom.empty()) bottom = top;
		h.tex = gs_texture_create_from_file(side.c_str());
		h.top = gs_texture_create_from_file(top.c_str());
		h.bottom = gs_texture_create_from_file(bottom.c_str());
		if (!h.tex || !h.top || !h.bottom) {
			clear_held(a, slot);
			return;
		}
		h.mode = 3;
		return;
	}

	h.tex = gs_texture_create_from_file(path.c_str());
	if (!h.tex) return;
	h.w = img.width();
	h.h = std::min(img.height(), img.width());
	h.texh = img.height();
	h.alpha.assign((size_t)h.w * h.h, 0);
	for (int y = 0; y < h.h; ++y)
		for (int x = 0; x < h.w; ++x)
			h.alpha[(size_t)y * h.w + x] = img.constScanLine(y)[(size_t)x * 4 + 3];
	h.mode = (!from_block && is_handheld_item(n)) ? 1 : 2;
}

void emit_item_voxels(const HeldItem &h, float length, float gxf, float gyf, bool vanilla)
{
	const int w = h.w, hh = h.h;
	const float us = vanilla ? 16.f / (float)w : length / (float)std::max(w, hh);
	const float gx = vanilla ? 0.f : w * gxf, gy = vanilla ? 16.f / us : hh * gyf;
	const float z0 = vanilla ? 7.5f : -us * 0.5f, z1 = vanilla ? 8.5f : us * 0.5f;
	auto solid = [&](int x, int y) {
		return x >= 0 && y >= 0 && x < w && y < hh && h.alpha[(size_t)y * w + x] > 8;
	};
	for (int py = 0; py < hh; ++py) {
		for (int px = 0; px < w; ++px) {
			if (!solid(px, py)) continue;
			const float x0 = ((float)px - gx) * us, x1 = x0 + us;
			const float y1 = (gy - (float)py) * us, y0 = y1 - us;
			const float u = ((float)px + 0.5f) / (float)w;
			const float v = ((float)py + 0.5f) / (float)h.texh;
			auto q = [&](V3 p0, V3 p1, V3 p2, V3 p3) { emit_quad(p0, p1, p2, p3, u, v, u, v); };
			q({x0, y1, z1}, {x1, y1, z1}, {x1, y0, z1}, {x0, y0, z1});
			q({x1, y1, z0}, {x0, y1, z0}, {x0, y0, z0}, {x1, y0, z0});
			if (!solid(px, py - 1)) q({x0, y1, z0}, {x1, y1, z0}, {x1, y1, z1}, {x0, y1, z1});
			if (!solid(px, py + 1)) q({x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1});
			if (!solid(px - 1, py)) q({x0, y1, z0}, {x0, y1, z1}, {x0, y0, z1}, {x0, y0, z0});
			if (!solid(px + 1, py)) q({x1, y1, z1}, {x1, y1, z0}, {x1, y0, z0}, {x1, y0, z1});
		}
	}
}

void emit_shield(const HeldItem &h)
{
	const TexInfo t = {(float)h.w, (float)h.texh, (float)h.w / 64.f};
	emit_box(t, 0.f, 0.f, 12.f, 22.f, 1.f, {0.f, 0.f, 1.5f}, 0.f, false);
	emit_box(t, 26.f, 0.f, 2.f, 6.f, 6.f, {0.f, 0.f, -2.f}, 0.f, false);
}

void emit_item_cube(int which, bool vanilla)
{
	const float lo = vanilla ? 0.f : -3.f, hi = vanilla ? 16.f : 3.f;
	const float x0 = lo, x1 = hi, y0 = lo, y1 = hi, z0 = lo, z1 = hi;
	if (which == 0) {
		emit_quad({x0, y1, z1}, {x1, y1, z1}, {x1, y0, z1}, {x0, y0, z1}, 0.f, 0.f, 1.f, 1.f);
		emit_quad({x1, y1, z0}, {x0, y1, z0}, {x0, y0, z0}, {x1, y0, z0}, 0.f, 0.f, 1.f, 1.f);
		emit_quad({x0, y1, z0}, {x0, y1, z1}, {x0, y0, z1}, {x0, y0, z0}, 0.f, 0.f, 1.f, 1.f);
		emit_quad({x1, y1, z1}, {x1, y1, z0}, {x1, y0, z0}, {x1, y0, z1}, 0.f, 0.f, 1.f, 1.f);
	} else if (which == 1) {
		emit_quad({x0, y1, z0}, {x1, y1, z0}, {x1, y1, z1}, {x0, y1, z1}, 0.f, 0.f, 1.f, 1.f);
	} else {
		emit_quad({x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, 0.f, 0.f, 1.f, 1.f);
	}
}

struct HeldTransform {
	float displayScale[3] = {1.f, 1.f, 1.f};
	float displayRot[3]   = {0.f, 0.f, 0.f};  // degrees, applied Z -> X -> Y
	float displayTrans[3] = {0.f, 0.f, 0.f};
	float extraRot[3]     = {0.f, 0.f, 0.f};  // degrees, applied Z -> Y -> X
	float baseScale       = 1.f;
	float handPos[3]      = {0.f, 0.f, 0.f};
};

static void emit_model_face(const ModelElement &el, const std::string &side, const ModelFace &mf,
                            const HeldTransform *xform = nullptr)
{
	// 8 corners of the cuboid in model space (0..16 typically).
	float c[8][3];
	for (int x = 0; x < 2; x++)
		for (int y = 0; y < 2; y++)
			for (int z = 0; z < 2; z++) {
				int i = x*4 + y*2 + z;
				c[i][0] = x ? el.to[0] : el.from[0];
				c[i][1] = y ? el.to[1] : el.from[1];
				c[i][2] = z ? el.to[2] : el.from[2];
			}

	// Per-element rotation about rotOrigin (unchanged from before).
	if (el.hasRotation && std::fabs(el.rotAngle) > 0.0001f) {
		float a = el.rotAngle * kPi / 180.f;
		float cs = std::cos(a), sn = std::sin(a);
		for (auto &v : c) {
			float x = v[0] - el.rotOrigin[0];
			float y = v[1] - el.rotOrigin[1];
			float z = v[2] - el.rotOrigin[2];
			float nx = x, ny = y, nz = z;
			if (el.rotAxis == 'x') { ny = y*cs - z*sn; nz = y*sn + z*cs; }
			else if (el.rotAxis == 'y') { nx = x*cs + z*sn; nz = -x*sn + z*cs; }
			else { nx = x*cs - y*sn; ny = x*sn + y*cs; }
			v[0] = nx + el.rotOrigin[0];
			v[1] = ny + el.rotOrigin[1];
			v[2] = nz + el.rotOrigin[2];
		}
	}

	// External transform (if provided). Pipeline matches Minecraft item rendering:
	//   local -> displayScale -> displayRot (Z,X,Y) -> displayTrans
	//         -> extraRot (Z,Y,X) -> baseScale -> handPos
	// Each corner is centred (subtract 8) before the transform, then re-offset
	// so the rest of the function (which subtracts 8 again) sees the final point.
	if (xform) {
		for (int i = 0; i < 8; ++i) {
			float px = c[i][0] - 8.f;
			float py = c[i][1] - 8.f;
			float pz = c[i][2] - 8.f;

			// 1. Display scale
			px *= xform->displayScale[0];
			py *= xform->displayScale[1];
			pz *= xform->displayScale[2];

			// 2. Display rotation: Z, then X, then Y
			float a, ca, sa, t1, t2;
			if (xform->displayRot[2] != 0.f) {
				a = xform->displayRot[2] * kPi / 180.f; ca = std::cos(a); sa = std::sin(a);
				t1 = px*ca - py*sa; t2 = px*sa + py*ca; px = t1; py = t2;
			}
			if (xform->displayRot[0] != 0.f) {
				a = xform->displayRot[0] * kPi / 180.f; ca = std::cos(a); sa = std::sin(a);
				t1 = py*ca - pz*sa; t2 = py*sa + pz*ca; py = t1; pz = t2;
			}
			if (xform->displayRot[1] != 0.f) {
				a = xform->displayRot[1] * kPi / 180.f; ca = std::cos(a); sa = std::sin(a);
				t1 = px*ca + pz*sa; t2 = -px*sa + pz*ca; px = t1; pz = t2;
			}

			// 3. Display translation
			px += xform->displayTrans[0];
			py += xform->displayTrans[1];
			pz += xform->displayTrans[2];

			// 4. Extra rotation (pose/arm): Z, Y, X
			if (xform->extraRot[2] != 0.f) {
				a = xform->extraRot[2] * kPi / 180.f; ca = std::cos(a); sa = std::sin(a);
				t1 = px*ca - py*sa; t2 = px*sa + py*ca; px = t1; py = t2;
			}
			if (xform->extraRot[1] != 0.f) {
				a = xform->extraRot[1] * kPi / 180.f; ca = std::cos(a); sa = std::sin(a);
				t1 = px*ca + pz*sa; t2 = -px*sa + pz*ca; px = t1; pz = t2;
			}
			if (xform->extraRot[0] != 0.f) {
				a = xform->extraRot[0] * kPi / 180.f; ca = std::cos(a); sa = std::sin(a);
				t1 = py*ca - pz*sa; t2 = py*sa + pz*ca; py = t1; pz = t2;
			}

			// 5. Base scale
			px *= xform->baseScale;
			py *= xform->baseScale;
			pz *= xform->baseScale;

			// 6. Hand position
			px += xform->handPos[0];
			py += xform->handPos[1];
			pz += xform->handPos[2];

			c[i][0] = px + 8.f;
			c[i][1] = py + 8.f;
			c[i][2] = pz + 8.f;
		}
	}

	// ---- unchanged from your existing function below this point ----
	int ids[4];
	if (side == "north") { int a[] = {6,2,0,4}; std::copy(a, a+4, ids); }
	else if (side == "south") { int a[] = {3,7,5,1}; std::copy(a, a+4, ids); }
	else if (side == "east") { int a[] = {7,6,4,5}; std::copy(a, a+4, ids); }
	else if (side == "west") { int a[] = {2,3,1,0}; std::copy(a, a+4, ids); }
	else if (side == "up") { int a[] = {2,6,7,3}; std::copy(a, a+4, ids); }
	else { int a[] = {0,4,5,1}; std::copy(a, a+4, ids); }

	float uv[4];
	if (mf.explicitUV) { for (int i = 0; i < 4; i++) uv[i] = mf.uv[i]; }
	else if (side == "north") { uv[0]=16.f-el.to[0]; uv[1]=16.f-el.to[1]; uv[2]=16.f-el.from[0]; uv[3]=16.f-el.from[1]; }
	else if (side == "south") { uv[0]=el.from[0]; uv[1]=16.f-el.to[1]; uv[2]=el.to[0]; uv[3]=16.f-el.from[1]; }
	else if (side == "west") { uv[0]=el.from[2]; uv[1]=16.f-el.to[1]; uv[2]=el.to[2]; uv[3]=16.f-el.from[1]; }
	else if (side == "east") { uv[0]=16.f-el.to[2]; uv[1]=16.f-el.to[1]; uv[2]=16.f-el.from[2]; uv[3]=16.f-el.from[1]; }
	else if (side == "up") { uv[0]=el.from[0]; uv[1]=el.from[2]; uv[2]=el.to[0]; uv[3]=el.to[2]; }
	else { uv[0]=el.from[0]; uv[1]=16.f-el.to[2]; uv[2]=el.to[0]; uv[3]=16.f-el.from[2]; }

	V3 p[4];
	for (int i = 0; i < 4; i++)
		p[i] = { c[ids[i]][0] - 8.f, c[ids[i]][1] - 8.f, c[ids[i]][2] - 8.f };

	const float uvScale = std::max(1.f, mf.uvScale);
	float u[4] = {uv[0]/uvScale, uv[2]/uvScale, uv[2]/uvScale, uv[0]/uvScale};
	float v[4] = {uv[1]/uvScale, uv[1]/uvScale, uv[3]/uvScale, uv[3]/uvScale};
	int turns = ((mf.rotation % 360) + 360) % 360 / 90;
	for (int r = 0; r < turns; r++) {
		float ou[4], ov[4];
		for (int i = 0; i < 4; i++) { ou[i] = u[(i+3)%4]; ov[i] = v[(i+3)%4]; }
		std::copy(ou, ou+4, u);
		std::copy(ov, ov+4, v);
	}
	tri_vert(p[0], u[0], v[0]);
	tri_vert(p[1], u[1], v[1]);
	tri_vert(p[2], u[2], v[2]);
	tri_vert(p[0], u[0], v[0]);
	tri_vert(p[2], u[2], v[2]);
	tri_vert(p[3], u[3], v[3]);
}

static void draw_held_model(Avatar *a, HeldItem &h,
                            float handX, float handY, float handZ,
                            float extraRotX = 0.f, float extraRotY = 0.f, float extraRotZ = 0.f)
{
	if (!h.is3D || h.elements.empty()) return;

	gs_effect_t *eff = a->fx_effect ? a->fx_effect : obs_get_base_effect(OBS_EFFECT_DEFAULT);
	if (!eff) return;

	// Pick which transform to use.
	const DisplayTransform *dt = nullptr;
	if (h.hasItemTransform) dt = &h.itemTransform;
	else {
		auto it = h.display.find("thirdperson_righthand");
		if (it != h.display.end()) dt = &it->second;
	}

	HeldTransform xf;
	xf.baseScale = 0.375f;
	xf.handPos[0] = handX;
	xf.handPos[1] = handY;
	xf.handPos[2] = handZ;
	xf.extraRot[0] = extraRotX;
	xf.extraRot[1] = extraRotY;
	xf.extraRot[2] = extraRotZ;
	if (dt) {
		xf.displayScale[0] = dt->scale[0];
		xf.displayScale[1] = dt->scale[1];
		xf.displayScale[2] = dt->scale[2];
		xf.displayRot[0]   = dt->rotation[0];
		xf.displayRot[1]   = dt->rotation[1];
		xf.displayRot[2]   = dt->rotation[2];
		xf.displayTrans[0] = dt->translation[0] / 16.f;
		xf.displayTrans[1] = dt->translation[1] / 16.f;
		xf.displayTrans[2] = dt->translation[2] / 16.f;
	}

	// Group faces by texture.
	struct FaceRef { const ModelElement *el; std::string side; ModelFace face; };
	std::map<gs_texture_t *, std::vector<FaceRef>> batches;
	const std::string root = a->item_dir;
	for (const ModelElement &el : h.elements) {
		for (const auto &fk : el.faces) {
			gs_texture_t *tex = nullptr;
			if (fk.second.texture == "#avatar_skin") tex = a->skin_texture;
			else                                     tex = model_texture(h, fk.second.texture, root);
			if (tex) batches[tex].push_back({&el, fk.first, fk.second});
		}
	}
	if (batches.empty()) return;

	gs_eparam_t *img   = gs_effect_get_param_by_name(eff, "image");
	gs_eparam_t *tintp = gs_effect_get_param_by_name(eff, "tint");

	while (gs_effect_loop(eff, "Draw")) {
		for (auto &kv : batches) {
			gs_effect_set_texture(img, kv.first);
			if (tintp) { vec4 tc = {1.f, 1.f, 1.f, 1.f}; gs_effect_set_vec4(tintp, &tc); }
			gs_effect_update_params(eff);

			gs_render_start(true);
			for (const FaceRef &fr : kv.second)
				emit_model_face(*fr.el, fr.side, fr.face, &xf);
			gs_vertbuffer_t *vb = gs_render_save();
			if (vb) {
				gs_load_vertexbuffer(vb);
				gs_draw(GS_TRIS, 0, 0);
				gs_vertexbuffer_destroy(vb);
			}
		}
	}
}

Pose pose_target(int idx, float t)
{
	Pose p;
	std::memset(&p, 0, sizeof(p));
	switch (idx) {
	case 1: p.drop = 10.f; p.legx = -1.4137f; p.legy = 0.314f; p.arx = p.alx = -0.628f; break;
	case 2:
		p.arx = -2.9f;
		p.arz = -0.25f + std::sin(t * 8.f) * 0.35f;
		p.elr = -0.25f;
		p.hr = -0.08f;
		break;
	case 3:
		p.arx = p.alx = -2.8f;
		p.arz = -0.3f;
		p.alz = 0.3f;
		p.elr = p.ell = -0.25f;
		p.lift = std::fabs(std::sin(t * 6.f)) * 2.f;
		break;
	case 4:
		p.arz = -0.5f;
		p.alz = 0.5f;
		p.arx = p.alx = -0.15f;
		p.elr = p.ell = -0.6f;
		p.hr = 0.1f;
		p.lift = 0.4f;
		break;
	case 5:
		p.arz = -0.62f;
		p.alz = 0.62f;
		p.fzr = 0.9f;
		p.fzl = -0.9f;
		break;
	case 6:
		p.arx = p.alx = -0.95f;
		p.arz = 0.75f;
		p.alz = -0.75f;
		p.elr = p.ell = -0.4f;
		break;
	case 7:
		p.arx = -1.2f;
		p.arz = 0.3f;
		p.elr = -1.6f;
		p.fzr = 0.3f;
		p.hp = 0.1f;
		p.hr = -0.12f;
		p.lean = 0.05f;
		break;
	case 8: p.lean = 0.2f; p.hp = 0.5f; p.hr = 0.1f; p.arx = p.alx = -0.2f; break;
	case 9: p.lean = 0.25f; p.hp = -0.12f; break;
	case 10: {
		float h = std::fabs(std::sin(t * 5.5f));
		p.lift = h * 3.f;
		p.arx = p.alx = -0.5f * h;
		p.arz = -0.15f * h;
		p.alz = 0.15f * h;
		p.elr = p.ell = -0.3f * h;
		break;
	}
	case 11:
		p.lift = 2.5f + std::sin(t * 2.f) * 0.8f;
		p.legx = 0.15f;
		p.knr = p.knl = 0.35f;
		p.arx = p.alx = -0.1f;
		p.arz = -0.2f;
		p.alz = 0.2f;
		break;
	case 12: {
		float ph = t * 5.5f;
		float s = std::sin(ph), c = std::cos(ph);
		p.lsr = s * 0.55f;
		p.lsl = -s * 0.55f;
		p.knr = std::max(0.f, -c) * 0.8f;
		p.knl = std::max(0.f, c) * 0.8f;
		p.arx = -s * 0.45f;
		p.alx = s * 0.45f;
		p.elr = -0.15f - std::max(0.f, s) * 0.3f;
		p.ell = -0.15f - std::max(0.f, -s) * 0.3f;
		p.lift = std::fabs(c) * 0.5f;
		break;
	}
	case 13: {
		float ph = t * 8.5f;
		float s = std::sin(ph), c = std::cos(ph);
		p.lsr = s * 0.9f;
		p.lsl = -s * 0.9f;
		p.knr = std::max(0.f, -c) * 1.4f;
		p.knl = std::max(0.f, c) * 1.4f;
		p.arx = -s * 0.8f;
		p.alx = s * 0.8f;
		p.elr = -0.9f - std::max(0.f, s) * 0.3f;
		p.ell = -0.9f - std::max(0.f, -s) * 0.3f;
		p.lift = 0.6f + std::fabs(c) * 1.0f;
		p.lean = 0.12f;
		break;
	}
	default: break;
	}
	return p;
}

/* ---------- OBS source ---------- */
const char *sa_name(void *) { return "Minecraft Skin Avatar (3D)"; }

void sa_update(void *data, obs_data_t *s)
{
	Avatar *a = static_cast<Avatar *>(data);
	const std::string assets_dir = obs_data_get_string(s, "assets_dir");
	a->assets_auto = obs_data_get_bool(s, "mc_assets_auto");
	std::string particle_dir =
		eff_dir(obs_data_get_string(s, "particle_dir"), assets_dir, a->assets_auto, "/particle");
	if (particle_dir != a->particle_dir || !a->fx_ready) {
		obs_enter_graphics();
		load_fx_textures(a, particle_dir);
		obs_leave_graphics();
	}
	std::string path = obs_data_get_string(s, "skin_path");
	if (path != a->skin_path || !a->img_loaded) { a->skin_path = path; load_skin(a); }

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
	a->position_x = (float)obs_data_get_double(s, "position_x");
	a->position_y = (float)obs_data_get_double(s, "position_y");
	a->view_preset = (int)obs_data_get_int(s, "view_preset");
	a->arm_mode = (int)obs_data_get_int(s, "arm_mode");
	a->pose = (int)obs_data_get_int(s, "pose");
	a->expression = (int)obs_data_get_int(s, "expression");
	a->sitting = obs_data_get_bool(s, "sitting");
	a->link_on = obs_data_get_bool(s, "link_on");
	a->held_style = (int)obs_data_get_int(s, "held_style");

	a->cursor_follow = obs_data_get_bool(s, "cursor_follow");
	a->cursor_mode = (int)obs_data_get_int(s, "cursor_mode");
	a->cursor_strength = (float)obs_data_get_double(s, "cursor_strength");
	a->cursor_invert = obs_data_get_bool(s, "cursor_invert");
	a->cursor_eyes = obs_data_get_bool(s, "cursor_eyes");
	if (a->cursor_follow) g_cursor_mode.store(a->cursor_mode);

	a->face_mode = (int)obs_data_get_int(s, "face_mode");
	parse_face_map(a, obs_data_get_string(s, "face_map"));
	a->eye_type = (int)obs_data_get_int(s, "eye_type");
	a->eye_color = (uint32_t)obs_data_get_int(s, "eye_color");
	a->blink_color = (uint32_t)obs_data_get_int(s, "blink_color");
	a->eye_row = (int)obs_data_get_int(s, "eye_row");
	a->eye_inset = (int)obs_data_get_int(s, "eye_inset");
	a->eye_w = (int)obs_data_get_int(s, "eye_w");
	a->eye_h = (int)obs_data_get_int(s, "eye_h");
	a->guides = obs_data_get_bool(s, "guides");
	a->blink_on = obs_data_get_bool(s, "blink_on");
	a->blink_min = (float)obs_data_get_double(s, "blink_min");
	a->blink_max = std::max(a->blink_min, (float)obs_data_get_double(s, "blink_max"));
	a->blink_ms = (float)obs_data_get_double(s, "blink_ms");
	a->double_chance = (float)obs_data_get_double(s, "double_chance");
	a->mouth_on = obs_data_get_bool(s, "mouth_on");
	a->mouth_style = (int)obs_data_get_int(s, "mouth_style");
	a->mouth_w = (float)obs_data_get_double(s, "mouth_w");
	a->mouth_row = (int)obs_data_get_int(s, "mouth_row");
	a->mouth_open_mode = (int)obs_data_get_int(s, "mouth_open_mode");
	a->mouth_offset = (float)obs_data_get_double(s, "mouth_offset");
	a->mouth_h = (float)obs_data_get_double(s, "mouth_h");
	a->mouth_color = (uint32_t)obs_data_get_int(s, "mouth_color");
	a->sway = (float)obs_data_get_double(s, "sway");
	a->bounce = (float)obs_data_get_double(s, "bounce");
	a->fx_type = (int)obs_data_get_int(s, "fx_type");
	a->fx_density = (float)obs_data_get_double(s, "fx_density");
	a->fx_speed = (float)obs_data_get_double(s, "fx_speed");
	a->fx_size = (float)obs_data_get_double(s, "fx_size");
	a->fx_wind = (float)obs_data_get_double(s, "fx_wind");

	std::string armor_dir = eff_dir(obs_data_get_string(s, "armor_dir"), assets_dir, a->assets_auto, "");
	bool armor_changed = armor_dir != a->armor_dir;
	for (int i = 0; i < 4; ++i) {
		int m = (int)obs_data_get_int(s, kArmorKeys[i]);
		if (m != a->armor_mat[i]) armor_changed = true;
		a->armor_mat[i] = m;
	}
	if (armor_changed) {
		a->armor_dir = armor_dir;
		obs_enter_graphics();
		load_armor(a);
		obs_leave_graphics();
	}

	const std::string item_dir = eff_dir("", assets_dir, a->assets_auto, "");
	const bool item_dir_changed = item_dir != a->item_dir;
	a->item_dir = item_dir;
	const char *held_keys[2] = {"held_item", "held_item_off"};
	for (int i = 0; i < 2; ++i) {
		const std::string nm = obs_data_get_string(s, held_keys[i]);
		if (nm != a->held[i].name || item_dir_changed) {
			a->held[i].name = nm;
			obs_enter_graphics();
			load_held(a, i);
			obs_leave_graphics();
		}
	}
	for (int i = 0; i < 6; ++i) a->foil[i] = obs_data_get_bool(s, kFoilKeys[i]);
	a->light_mode = (int)obs_data_get_int(s, "light_mode");
	a->light_strength = (float)obs_data_get_double(s, "light_strength");
	a->light_angle = (float)obs_data_get_double(s, "light_angle");

	a->show_outer_layer = obs_data_get_bool(s, "show_outer_layer");
	a->skin_layers = obs_data_get_bool(s, "skin_layers");
	a->layer_depth = (float)obs_data_get_double(s, "layer_depth");
	a->cape_enabled = obs_data_get_bool(s, "cape_enabled");
	a->cape_strength = (float)obs_data_get_double(s, "cape_strength");
	std::string cape = obs_data_get_string(s, "cape_path");
	if (cape != a->cape_path) {
		a->cape_path = cape;
		obs_enter_graphics();
		load_cape(a);
		obs_leave_graphics();
	}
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
	obs_data_set_default_double(s, "position_x", -50.0);
	obs_data_set_default_double(s, "position_y", -10.0);
	obs_data_set_default_int(s, "view_preset", 0);
	obs_data_set_default_int(s, "arm_mode", 0);
	obs_data_set_default_int(s, "pose", 0);
	obs_data_set_default_int(s, "expression", 0);
	obs_data_set_default_bool(s, "sitting", false);
	obs_data_set_default_bool(s, "cursor_follow", false);
	obs_data_set_default_int(s, "cursor_mode", 0);
	obs_data_set_default_double(s, "cursor_strength", 1.0);
	obs_data_set_default_bool(s, "cursor_invert", false);
	obs_data_set_default_bool(s, "cursor_eyes", true);
	obs_data_set_default_int(s, "face_mode", 0);
	obs_data_set_default_string(s, "face_map", kDefaultMap);
	obs_data_set_default_int(s, "eye_type", 0);
	obs_data_set_default_int(s, "eye_color", 0xFF181818);
	obs_data_set_default_int(s, "blink_color", 0xFF181818);
	obs_data_set_default_int(s, "eye_row", 4);
	obs_data_set_default_int(s, "eye_inset", 1);
	obs_data_set_default_int(s, "eye_w", 2);
	obs_data_set_default_int(s, "eye_h", 2);
	obs_data_set_default_bool(s, "guides", false);
	obs_data_set_default_bool(s, "blink_on", true);
	obs_data_set_default_double(s, "blink_min", 2.0);
	obs_data_set_default_double(s, "blink_max", 6.0);
	obs_data_set_default_double(s, "blink_ms", 140.0);
	obs_data_set_default_double(s, "double_chance", 15.0);
	obs_data_set_default_bool(s, "mouth_on", true);
	obs_data_set_default_int(s, "mouth_style", 0);
	obs_data_set_default_double(s, "mouth_w", 4.0);
	obs_data_set_default_int(s, "mouth_row", 6);
	obs_data_set_default_int(s, "mouth_open_mode", 1);
	obs_data_set_default_double(s, "mouth_offset", 0.5);
	obs_data_set_default_double(s, "mouth_h", 1.5);
	obs_data_set_default_int(s, "mouth_color", 0xFF101028);
	obs_data_set_default_double(s, "sway", 1.0);
	obs_data_set_default_double(s, "bounce", 1.0);
	obs_data_set_default_string(s, "particle_dir", "");
	obs_data_set_default_int(s, "fx_type", 0);
	obs_data_set_default_double(s, "fx_density", 1.0);
	obs_data_set_default_double(s, "fx_speed", 1.0);
	obs_data_set_default_double(s, "fx_size", 1.0);
	obs_data_set_default_double(s, "fx_wind", 0.0);
	obs_data_set_default_bool(s, "show_outer_layer", true);
	obs_data_set_default_bool(s, "skin_layers", true);
	obs_data_set_default_double(s, "layer_depth", 0.6);
	obs_data_set_default_string(s, "cape_path", "");
	obs_data_set_default_bool(s, "cape_enabled", true);
	obs_data_set_default_double(s, "cape_strength", 1.0);
	obs_data_set_default_string(s, "armor_dir", "");
	for (int i = 0; i < 4; ++i) obs_data_set_default_int(s, kArmorKeys[i], 0);
	obs_data_set_default_bool(s, "link_on", false);
	obs_data_set_default_string(s, "held_item", "");
	obs_data_set_default_int(s, "held_style", 1);
	obs_data_set_default_string(s, "held_item_off", "");
	for (int i = 0; i < 6; ++i) obs_data_set_default_bool(s, kFoilKeys[i], false);
	obs_data_set_default_int(s, "light_mode", 0);
	obs_data_set_default_double(s, "light_strength", 1.0);
	obs_data_set_default_double(s, "light_angle", 0.0);
	obs_data_set_default_bool(s, "mc_assets_auto", false);
	obs_data_set_default_string(s, "mc_assets_version", "");
	obs_data_set_default_string(s, "assets_dir", "");
	obs_data_set_default_bool(s, "mc_sync", false);
	obs_data_set_default_string(s, "mc_username", "");
	obs_data_set_default_int(s, "mc_refresh_sec", 15);
	obs_data_set_default_bool(s, "mc_cape", true);
}

bool add_audio_sources(void *param, obs_source_t *src)
{
	if (obs_source_get_output_flags(src) & OBS_SOURCE_AUDIO) {
		const char *n = obs_source_get_name(src);
		obs_property_list_add_string(static_cast<obs_property_t *>(param), n, n);
	}
	return true;
}

bool mc_refresh_clicked(obs_properties_t *, obs_property_t *, void *)
{
	g_mc_force.store(true);
	return false;
}

bool assets_refresh_clicked(obs_properties_t *, obs_property_t *, void *)
{
	g_assets_force.store(true);
	return false;
}

bool hurt_test_clicked(obs_properties_t *, obs_property_t *, void *)
{
	g_hurt_test.store(1.f);
	return false;
}

bool remove_skin_clicked(obs_properties_t *, obs_property_t *, void *data)
{
	Avatar *a = static_cast<Avatar *>(data);
	if (!a || !a->self) return false;
	obs_data_t *st = obs_source_get_settings(a->self);
	obs_data_set_string(st, "skin_path", "");
	obs_source_update(a->self, st);
	obs_data_release(st);
	return true;
}

bool remove_cape_clicked(obs_properties_t *, obs_property_t *, void *data)
{
	Avatar *a = static_cast<Avatar *>(data);
	if (!a || !a->self) return false;
	obs_data_t *st = obs_source_get_settings(a->self);
	obs_data_set_string(st, "cape_path", "");
	obs_source_update(a->self, st);
	obs_data_release(st);
	return true;
}

obs_properties_t *sa_props(void *)
{
	obs_properties_t *p = obs_properties_create();
	obs_properties_add_path(p, "skin_path", "Skin PNG", OBS_PATH_FILE, "PNG skin (*.png)", nullptr);
	obs_properties_add_button(p, "skin_clear", "Remove skin image", remove_skin_clicked);
	obs_property_t *l = obs_properties_add_list(p, "audio_source", "Audio source", OBS_COMBO_TYPE_LIST,
						    OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(l, "(none)", "");
	obs_enum_sources(add_audio_sources, l);
	obs_properties_add_float_slider(p, "threshold_db", "Talk threshold (dB)", -80.0, 0.0, 1.0);
	obs_properties_add_float_slider(p, "range_db", "Mouth range (dB)", 5.0, 50.0, 1.0);
	obs_properties_add_int(p, "width", "Canvas width", 100, 4096, 1);
	obs_properties_add_int(p, "height", "Canvas height", 100, 4096, 1);
	obs_property_t *vp = obs_properties_add_list(p, "view_preset", "View", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	const char *vnames[kViewCount] = {"Custom (use Turn slider)", "Front", "Three-quarter", "Side", "Back"};
	for (int i = 0; i < kViewCount; i++) obs_property_list_add_int(vp, vnames[i], i);
	obs_properties_add_float_slider(p, "cam_yaw", "Turn (degrees)", -90.0, 90.0, 1.0);
	obs_properties_add_float_slider(p, "cam_pitch", "Tilt (degrees)", -30.0, 60.0, 1.0);
	obs_properties_add_float_slider(p, "cam_zoom", "Zoom", 0.3, 4.0, 0.05);
	obs_properties_add_float_slider(p, "position_x", "Avatar position X", -100.0, 100.0, 1.0);
	obs_properties_add_float_slider(p, "position_y", "Avatar position Y", -100.0, 100.0, 1.0);
	obs_property_t *arms = obs_properties_add_list(p, "arm_mode", "Arm width", OBS_COMBO_TYPE_LIST,
						       OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(arms, "Auto-detect", 0);
	obs_property_list_add_int(arms, "Wide (Steve)", 1);
	obs_property_list_add_int(arms, "Slim (Alex)", 2);

	obs_properties_t *cur = obs_properties_create();
	obs_properties_add_bool(cur, "cursor_follow", "Head follows the mouse cursor");
	obs_property_t *cm = obs_properties_add_list(cur, "cursor_mode", "Screen to follow", OBS_COMBO_TYPE_LIST,
						     OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(cm, "The monitor the cursor is on", 0);
	obs_property_list_add_int(cm, "All monitors as one big screen", 1);
	obs_property_list_add_int(cm, "Primary monitor only", 2);
	obs_properties_add_float_slider(cur, "cursor_strength", "How far the head turns", 0.1, 2.0, 0.05);
	obs_properties_add_bool(cur, "cursor_eyes", "Pupils look at the cursor too (face map)");
	obs_properties_add_bool(cur, "cursor_invert", "Mirror left and right");
	obs_properties_add_group(p, "cursor_group", "Cursor follow", OBS_GROUP_NORMAL, cur);

	obs_properties_t *layers = obs_properties_create();
	obs_properties_add_bool(layers, "show_outer_layer", "Show outer skin layer");
	obs_properties_add_bool(layers, "skin_layers", "Enable 3D skin layers");
	obs_properties_add_float_slider(layers, "layer_depth", "3D pixel depth", 0.05, 0.8, 0.01);
	obs_properties_add_path(layers, "cape_path", "Cape texture PNG", OBS_PATH_FILE, "PNG image (*.png)", nullptr);
	obs_properties_add_button(layers, "cape_clear", "Remove cape image", remove_cape_clicked);
	obs_properties_add_bool(layers, "cape_enabled", "Enable cape");
	obs_properties_add_float_slider(layers, "cape_strength", "Cape movement", 0.0, 2.5, 0.05);
	obs_properties_add_group(p, "layers_group", "3D Skin Layers and Cape", OBS_GROUP_NORMAL, layers);
	obs_properties_t *pg = obs_properties_create();
	obs_property_t *po = obs_properties_add_list(pg, "pose", "Pose", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	const char *pnames[kPoseCount] = {"Standing", "Sitting", "Wave", "Cheer", "Shrug", "Hands on hips",
					  "Arms crossed", "Thinking", "Dozing", "Lean forward", "Hop", "Float",
					  "Walk", "Run"};
	for (int i = 0; i < kPoseCount; i++) obs_property_list_add_int(po, pnames[i], i);
	obs_properties_add_bool(pg, "sitting", "Sitting (overrides pose)");
	obs_property_t *ex = obs_properties_add_list(pg, "expression", "Expression", OBS_COMBO_TYPE_LIST,
						     OBS_COMBO_FORMAT_INT);
	const char *enames[kExprCount] = {"None", "Blush", "Sweat drop", "Tears", "Anger mark", "Gloom", "Tired", "Wink"};
	for (int i = 0; i < kExprCount; i++) obs_property_list_add_int(ex, enames[i], i);
	obs_properties_add_group(p, "pose_group", "Pose and expression", OBS_GROUP_NORMAL, pg);

	obs_properties_t *eyes = obs_properties_create();
	obs_property_t *fm = obs_properties_add_list(eyes, "face_mode", "Face mode", OBS_COMBO_TYPE_LIST,
						     OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(fm, "Simple (eye type and sliders only)", 0);
	obs_property_list_add_int(fm, "Face map (simple eyes and mouth fill in anything the map leaves out)", 1);
	obs_property_t *mp = obs_properties_add_text(eyes, "face_map",
						     "Face map: 1/2 eyes, 3/4 brows, 5 mouth, 6 wide mouth, 7/8 pupils (right/left), . empty",
						     OBS_TEXT_MULTILINE);
	obs_property_set_long_description(mp, "8 lines of 8 characters. Line 1 is the top row of the face. Use the guides checkbox to see it.");
	obs_property_t *et = obs_properties_add_list(eyes, "eye_type", "Eye style (works with the face map too)", OBS_COMBO_TYPE_LIST,
						     OBS_COMBO_FORMAT_INT);
	const char *names[kEyeTypeCount] = {"Skin default", "Dots", "Wide", "Happy", "Sleepy", "X", "Line"};
	for (int i = 0; i < kEyeTypeCount; i++) obs_property_list_add_int(et, names[i], i);
	obs_properties_add_color(eyes, "eye_color", "Eye color");
	obs_properties_add_int_slider(eyes, "eye_row", "Eye row (simple eyes)", 2, 6, 1);
	obs_properties_add_int_slider(eyes, "eye_inset", "Eye inset (simple eyes)", 0, 3, 1);
	obs_properties_add_int_slider(eyes, "eye_w", "Eye width (simple eyes)", 1, 3, 1);
	obs_properties_add_int_slider(eyes, "eye_h", "Eye height (simple eyes)", 1, 3, 1);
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
	obs_property_t *ms = obs_properties_add_list(mouth, "mouth_style", "Mouth style", OBS_COMBO_TYPE_LIST,
						     OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(ms, "Automatic (face map if it has a mouth, otherwise the bar)", 0);
	obs_property_list_add_int(ms, "Bar (the simple mouth settings below)", 1);
	obs_property_list_add_int(ms, "Face map mouth (falls back to the bar if the map has none)", 2);
	obs_properties_add_float_slider(mouth, "mouth_w", "Bar mouth width", 1.0, 6.0, 0.5);
	obs_properties_add_int_slider(mouth, "mouth_row", "Bar mouth row", 4, 7, 1);
	obs_property_t *om = obs_properties_add_list(mouth, "mouth_open_mode", "Bar opens from",
						     OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(om, "Top", 0);
	obs_property_list_add_int(om, "Middle", 1);
	obs_property_list_add_int(om, "Bottom", 2);
	obs_properties_add_float_slider(mouth, "mouth_offset", "Bar vertical offset", -2.0, 2.0, 0.25);
	obs_properties_add_float_slider(mouth, "mouth_h", "Bar max height", 1.0, 3.0, 0.25);
	obs_properties_add_color(mouth, "mouth_color", "Mouth color");
	obs_properties_add_group(p, "mouth_group", "Mouth", OBS_GROUP_NORMAL, mouth);
	obs_properties_add_bool(p, "guides", "Show alignment guides");
	obs_properties_t *fx = obs_properties_create();
	obs_property_t *ft = obs_properties_add_list(fx, "fx_type", "Effect", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	const char *fnames[kFxCount] = {"None", "Rain", "Snow", "Sakura petals", "Autumn leaves", "Embers",
					"Fireflies", "Bubbles", "Confetti", "Hearts", "Sparkles", "Enchanting glyphs"};
	for (int i = 0; i < kFxCount; i++) obs_property_list_add_int(ft, fnames[i], i);
	obs_properties_add_path(fx, "particle_dir", "Minecraft particle texture folder (optional)", OBS_PATH_DIRECTORY, nullptr, nullptr);
	obs_properties_add_float_slider(fx, "fx_density", "Amount", 0.1, 2.5, 0.05);
	obs_properties_add_float_slider(fx, "fx_speed", "Speed", 0.2, 3.0, 0.05);
	obs_properties_add_float_slider(fx, "fx_size", "Size", 0.4, 3.0, 0.05);
	obs_properties_add_float_slider(fx, "fx_wind", "Wind", -2.0, 2.0, 0.05);
	obs_properties_add_group(p, "fx_group", "Particles", OBS_GROUP_NORMAL, fx);
	obs_properties_t *mc = obs_properties_create();
	obs_properties_add_bool(mc, "mc_sync", "Sync skin from a Minecraft (Java) account");
	obs_properties_add_text(mc, "mc_username", "Username or UUID", OBS_TEXT_DEFAULT);
	obs_properties_add_int_slider(mc, "mc_refresh_sec", "Check for a new skin every (seconds)", 5, 300, 1);
	obs_properties_add_bool(mc, "mc_cape", "Also sync the cape (clears the cape if the account has none)");
	obs_properties_add_button(mc, "mc_refresh_now", "Check now", mc_refresh_clicked);
	obs_properties_add_group(p, "mc_group", "Minecraft account sync", OBS_GROUP_NORMAL, mc);

	obs_properties_t *ag = obs_properties_create();
	obs_properties_add_path(ag, "armor_dir", "Armor texture folder (optional)", OBS_PATH_DIRECTORY, nullptr, nullptr);
	const char *slot_names[4] = {"Helmet", "Chestplate", "Leggings", "Boots"};
	for (int i = 0; i < 4; ++i) {
		obs_property_t *al = obs_properties_add_list(ag, kArmorKeys[i], slot_names[i], OBS_COMBO_TYPE_LIST,
													 OBS_COMBO_FORMAT_INT);
		for (int m = 0; m < kArmorMatCount; ++m) obs_property_list_add_int(al, kArmorNames[m], m);
	}
	obs_properties_add_group(p, "armor_group", "Armor", OBS_GROUP_NORMAL, ag);

	obs_properties_t *lg = obs_properties_create();
	obs_properties_add_bool(lg, "link_on", "Link to the Minecraft mod (armor and damage flash)");
	obs_properties_add_button(lg, "hurt_test", "Test damage flash", hurt_test_clicked);
	obs_properties_add_text(lg, "held_item", "Main hand item (set by the mod, or type e.g. diamond_sword)", OBS_TEXT_DEFAULT);
	obs_properties_add_text(lg, "held_item_off", "Offhand item (set by the mod, or type e.g. shield)", OBS_TEXT_DEFAULT);
	obs_property_t *hs = obs_properties_add_list(lg, "held_style", "Held item style", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(hs, "Like in game (sideways)", 1);
	obs_property_list_add_int(hs, "Faces the camera (easier to see)", 0);
	obs_properties_add_group(p, "link_group", "Minecraft game link", OBS_GROUP_NORMAL, lg);

	obs_properties_t *lt = obs_properties_create();
	obs_property_t *lm = obs_properties_add_list(lt, "light_mode", "Lighting", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(lm, "Off", 0);
	obs_property_list_add_int(lm, "Minecraft (soft)", 1);
	obs_property_list_add_int(lm, "Dramatic", 2);
	obs_properties_add_float_slider(lt, "light_strength", "Strength", 0.0, 1.0, 0.05);
	obs_properties_add_float_slider(lt, "light_angle", "Light direction (left to right)", -90.0, 90.0, 1.0);
	obs_properties_add_group(p, "light_group", "Lighting", OBS_GROUP_NORMAL, lt);

	obs_properties_t *tg = obs_properties_create();
	obs_properties_add_bool(tg, "mc_assets_auto", "Download textures from Mojang automatically (needs internet once)");
	obs_properties_add_text(tg, "mc_assets_version", "Minecraft version (blank = latest)", OBS_TEXT_DEFAULT);
	obs_properties_add_path(tg, "assets_dir", "Or use an extracted textures folder", OBS_PATH_DIRECTORY, nullptr, nullptr);
	obs_properties_add_button(tg, "assets_now", "Download / refresh now", assets_refresh_clicked);
	obs_properties_add_group(p, "assets_group", "Minecraft textures (items, armor, particles)", OBS_GROUP_NORMAL, tg);

	obs_properties_add_float_slider(p, "sway", "Head sway and idle motion", 0.0, 3.0, 0.05);
	obs_properties_add_float_slider(p, "bounce", "Talk reaction", 0.0, 3.0, 0.05);
	return p;
}

void cycle_setting(Avatar *a, const char *key, int &field, int count)
{
	field = (field + 1) % count;
	obs_data_t *st = obs_source_get_settings(a->self);
	obs_data_set_int(st, key, field);
	obs_data_release(st);
}

void hk_blink(void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed)
{
	if (pressed) start_blink(static_cast<Avatar *>(data), false);
}

void hk_eyes(void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed)
{
	if (pressed) { Avatar *a = static_cast<Avatar *>(data); cycle_setting(a, "eye_type", a->eye_type, kEyeTypeCount); }
}

void hk_pose(void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed)
{
	if (pressed) { Avatar *a = static_cast<Avatar *>(data); cycle_setting(a, "pose", a->pose, kPoseCount); }
}

void hk_expr(void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed)
{
	if (pressed) { Avatar *a = static_cast<Avatar *>(data); cycle_setting(a, "expression", a->expression, kExprCount); }
}

void hk_view(void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed)
{
	if (pressed) { Avatar *a = static_cast<Avatar *>(data); cycle_setting(a, "view_preset", a->view_preset, kViewCount); }
}

void hk_sit(void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed)
{
	if (!pressed) return;
	Avatar *a = static_cast<Avatar *>(data);
	a->sitting = !a->sitting;
	obs_data_t *st = obs_source_get_settings(a->self);
	obs_data_set_bool(st, "sitting", a->sitting);
	obs_data_release(st);
}

void *sa_create(obs_data_t *settings, obs_source_t *source)
{
	Avatar *a = new Avatar();
	std::memset(a->facepx, 0, sizeof(a->facepx));
	std::memset(a->fmap, 0, sizeof(a->fmap));
	std::memset(&a->cur, 0, sizeof(a->cur));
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
	char *fx_error = nullptr;
	a->fx_effect = gs_effect_create(kTintEffect, "skin_avatar_tint.effect", &fx_error);
	if (!a->fx_effect)
		obs_log(LOG_WARNING, "skin avatar: particle tint shader failed (%s); particles will be untinted",
			fx_error ? fx_error : "unknown error");
	bfree(fx_error);
	obs_leave_graphics();

	sa_update(a, settings);
	a->yaw_eff = a->cam_yaw;
	a->hk_blink = obs_hotkey_register_source(source, "skin_avatar.blink", "Skin Avatar: Blink", hk_blink, a);
	a->hk_eyes = obs_hotkey_register_source(source, "skin_avatar.eyes", "Skin Avatar: Next eye type", hk_eyes, a);
	a->hk_sit = obs_hotkey_register_source(source, "skin_avatar.sit", "Skin Avatar: Toggle sitting", hk_sit, a);
	a->hk_pose = obs_hotkey_register_source(source, "skin_avatar.pose", "Skin Avatar: Next pose", hk_pose, a);
	a->hk_expr = obs_hotkey_register_source(source, "skin_avatar.expr", "Skin Avatar: Next expression", hk_expr, a);
	a->hk_view = obs_hotkey_register_source(source, "skin_avatar.view", "Skin Avatar: Next view", hk_view, a);
	return a;
}

void sa_destroy(void *data)
{
	Avatar *a = static_cast<Avatar *>(data);
	detach_audio(a);
	obs_enter_graphics();
	if (a->skin_texture) gs_texture_destroy(a->skin_texture);
	if (a->cape_texture) gs_texture_destroy(a->cape_texture);
	clear_fx_textures(a);
	clear_held(a, 0);
	clear_held(a, 1);
	for (int i = 0; i < 4; ++i)
		if (a->armor_tex[i]) gs_texture_destroy(a->armor_tex[i]);
	if (a->fx_effect) gs_effect_destroy(a->fx_effect);
	if (a->render) gs_texrender_destroy(a->render);
	if (a->sampler) gs_samplerstate_destroy(a->sampler);
	obs_leave_graphics();
	delete a;
}

uint32_t sa_width(void *data) { return static_cast<Avatar *>(data)->width; }
uint32_t sa_height(void *data) { return static_cast<Avatar *>(data)->height; }

void sa_tick(void *data, float dt)
{
	Avatar *a = static_cast<Avatar *>(data);
	dt = std::min(dt, 0.05f);
	a->t += dt;
	float t = a->t;

	if (!a->audio_src && !a->audio_name.empty()) {
		a->retry -= dt;
		if (a->retry <= 0.f) { a->retry = 1.f; attach_audio(a); }
	}

	float level = a->rms.load();
	uint64_t age = os_gettime_ns() - a->rms_time.load();
	if (age > 150000000ULL) level = 0.f;
	float db = 20.f * std::log10(level + 1e-9f);
	float target = std::clamp((db - a->thr_db) / std::max(1.f, a->range_db), 0.f, 1.f);
	float rate = target > a->open ? 28.f : 12.f;
	a->open += (target - a->open) * std::min(1.f, dt * rate);

	if (a->blink_on) {
		a->next_blink -= dt;
		if (a->next_blink <= 0.f) { start_blink(a, true); a->next_blink = rnd(a->blink_min, a->blink_max); }
	}
	if (a->blink_left > 0.f) {
		a->blink_left -= dt;
		if (a->blink_left <= 0.f && a->double_pending) { a->double_pending = false; a->double_gap = 0.1f; }
	} else if (a->double_gap > 0.f) {
		a->double_gap -= dt;
		if (a->double_gap <= 0.f) a->blink_left = a->blink_ms / 1000.f;
	}

	Pose tg = pose_target(a->sitting ? 1 : a->pose, t);
	float kk = 1.f - std::exp(-dt * 9.f);
	float *c = reinterpret_cast<float *>(&a->cur);
	const float *g = reinterpret_cast<const float *>(&tg);
	for (size_t i = 0; i < sizeof(Pose) / sizeof(float); i++) c[i] += (g[i] - c[i]) * kk;

	a->talk += (a->open - a->talk) * std::min(1.f, dt * 2.5f);
	float onset = a->open - a->prev_open;
	a->prev_open = a->open;
	if (onset > 0.03f) {
		float o = std::min(onset, 0.5f);
		a->bob.v += o * 60.f * a->bounce;
		a->nod.v += o * 3.f * a->bounce;
		if (rnd(0.f, 1.f) < 0.5f) a->armR.v -= o * 6.f * a->bounce;
		else a->armL.v -= o * 6.f * a->bounce;
	}
	a->bob.step(0.f, 110.f, 8.5f, dt);
	a->nod.step(0.f, 80.f, 7.f, dt);
	a->armR.step(a->talk * 0.35f * nz(t * 1.3f, 3.f) * a->bounce, 40.f, 7.f, dt);
	a->armL.step(a->talk * 0.35f * nz(t * 1.1f, 7.f) * a->bounce, 40.f, 7.f, dt);

	if (a->cursor_follow) {
		// Head (and optionally pupils) track the mouse. Right on the screen is the avatar's
		// right as seen by the viewer; "Mirror left and right" flips it.
		float nx = g_cursor_x.load();
		float ny = g_cursor_y.load();
		if (a->cursor_invert) nx = -nx;
		const float k = a->cursor_strength;
		a->look_yaw = nx * 0.55f * k;
		a->look_pitch = ny * 0.30f * k;
		a->look_roll = -nx * 0.05f * k;
		a->gaze_x = a->cursor_eyes ? (nx > 0.3f ? 1 : (nx < -0.3f ? -1 : 0)) : 0;
		a->gaze_y = a->cursor_eyes ? (ny > 0.35f ? 1 : (ny < -0.35f ? -1 : 0)) : 0;
		a->next_look = 1.f;
	} else {
		a->next_look -= dt;
		if (a->next_look <= 0.f) {
			a->next_look = rnd(1.5f, 4.f);
			float r = rnd(0.f, 1.f);
			if (r < 0.45f) {
				a->gaze_x = 0; a->gaze_y = 0;
				a->look_yaw = rnd(-0.06f, 0.06f) * a->sway;
				a->look_pitch = rnd(-0.03f, 0.04f) * a->sway;
				a->look_roll = rnd(-0.04f, 0.04f) * a->sway;
			} else {
				a->gaze_x = r < 0.72f ? -1 : 1;
				a->gaze_y = rnd(0.f, 1.f) < 0.3f ? (rnd(0.f, 1.f) < 0.5f ? -1 : 1) : 0;
				a->look_yaw = a->gaze_x * rnd(0.08f, 0.22f) * a->sway;
				a->look_pitch = a->gaze_y * 0.07f * a->sway;
				a->look_roll = -a->gaze_x * 0.04f * a->sway;
			}
		}
	}
	a->hy.step(a->look_yaw + nz(t * 0.5f, 1.f) * 0.02f * a->sway, 28.f, 9.f, dt);
	a->hp.step(a->look_pitch + nz(t * 0.45f, 4.f) * 0.015f * a->sway, 28.f, 9.f, dt);
	a->hr.step(a->look_roll + nz(t * 0.4f, 8.f) * 0.012f * a->sway, 28.f, 9.f, dt);
	a->sway_x = nz(t * 0.3f, 11.f) * 0.3f * a->sway;
	a->sway_roll = nz(t * 0.27f, 5.f) * 0.02f * a->sway;

	if (a->open > 0.75f) a->brow_up = true;
	else if (a->open < 0.45f) a->brow_up = false;

	static const float view_yaw[kViewCount] = {0.f, 0.f, 28.f, 90.f, 180.f};
	float ty = a->view_preset == 0 ? a->cam_yaw : view_yaw[a->view_preset];
	float old_yaw = a->yaw_eff;
	a->yaw_eff += (ty - a->yaw_eff) * (1.f - std::exp(-dt * 5.f));
	float turn_rate = (a->yaw_eff - old_yaw) / std::max(dt, 0.001f);
	// Positive X rotation sends the hanging lower edge backward (away from
	// the torso).  The previous negative rest angle folded it through the body.
	float cape_angle = 0.10f - std::sin(t * 1.7f) * 0.035f
			 - std::clamp(turn_rate * 0.0025f, -0.35f, 0.35f)
			 - std::clamp(a->bob.v * -0.003f, -0.25f, 0.25f);
	// Never let the bottom swing forward through the torso.
	float cape_target = std::clamp(cape_angle, 0.06f, 0.75f) * a->cape_strength;
	a->cape_spring.step(cape_target, 18.f, 5.5f, dt);

	fx_update(a, dt);
}

struct Box { float c0 = 99.f, r0 = 99.f, c1 = -99.f, r1 = -99.f; bool ok = false; };

void draw_scene(Avatar *a)
{
	TexInfo ti = {(float)a->skin_width, (float)a->skin_height, (float)a->skin_width / 64.f};
	bool modern = a->skin_height >= a->skin_width;
	bool slim = a->arm_mode == 2 || (a->arm_mode == 0 && a->detected_slim);
	float aw = slim ? 3.f : 4.f;
	float t = a->t;
	float open = a->open;
	const Pose &P = a->cur;

	float head_yaw = a->hy.x + P.hy;
	float head_pitch = a->hp.x + a->nod.x + P.hp;
	float head_roll = a->hr.x + P.hr;
	float br = std::sin(t * 1.9f) * 0.12f;
	float bob = std::clamp(a->bob.x, -1.5f, 3.f) * (1.f - 0.5f * P.drop / 10.f);
	float body_y = P.lift + bob - P.drop;
	float idle_arm = std::sin(t * 1.5f) * 0.03f;
	float rarm = P.arx + a->armR.x + idle_arm;
	float larm = P.alx + a->armL.x - idle_arm;
	if (a->held_style == 1) {
		if (a->held[0].tex && a->held[0].mode != 0) rarm = rarm * 0.5f - kPi / 10.f;
		if (a->held[1].tex && a->held[1].mode != 0) larm = larm * 0.5f - kPi / 10.f;
	}
	float relbow = P.elr - 0.06f - a->talk * 0.35f * (0.5f + 0.5f * nz(t * 2.1f, 5.f));
	float lelbow = P.ell - 0.06f - a->talk * 0.35f * (0.5f + 0.5f * nz(t * 1.9f, 9.f));

	float aspect = (float)a->width / (float)a->height;
	float dist = 46.f / std::max(0.1f, a->cam_zoom);

	gs_projection_push();
	gs_perspective(45.f, aspect, 1.f, 500.f);
	gs_matrix_push();
	gs_matrix_identity();
	gs_matrix_translate3f(0.f, 0.f, -dist);
	gs_matrix_rotaa4f(1.f, 0.f, 0.f, a->cam_pitch * kPi / 180.f);
	gs_matrix_translate3f(0.f, -16.f + 0.5f * P.drop, 0.f);

	auto root_in = [&]() {
		gs_matrix_push();
		float offset_x = a->position_x * view_half_width(a) / 100.f;
		float offset_y = a->position_y * view_half_height(a) / 100.f;
		gs_matrix_translate3f(offset_x + a->sway_x, offset_y + body_y, 0.f);
		gs_matrix_translate3f(0.f, 12.f, 0.f);
		gs_matrix_rotaa4f(0.f, 1.f, 0.f, a->yaw_eff * kPi / 180.f);
		gs_matrix_rotaa4f(0.f, 0.f, 1.f, a->sway_roll);
		gs_matrix_translate3f(0.f, -12.f, 0.f);
	};
	auto upper_in = [&]() {
		gs_matrix_push();
		gs_matrix_translate3f(0.f, 12.f + br, 0.f);
		gs_matrix_rotaa4f(1.f, 0.f, 0.f, P.lean);
		gs_matrix_translate3f(0.f, -12.f, 0.f);
	};
	auto head_in = [&]() {
		gs_matrix_push();
		gs_matrix_translate3f(0.f, 24.f, 0.f);
		gs_matrix_rotaa4f(0.f, 1.f, 0.f, head_yaw);
		gs_matrix_rotaa4f(1.f, 0.f, 0.f, head_pitch);
		gs_matrix_rotaa4f(0.f, 0.f, 1.f, head_roll);
	};

	const TexInfo *cur_ti = &ti;

	gs_effect_t *eff = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	const float hurt = std::max(a->link_on ? g_link_hurt.load() : 0.f, g_hurt_test.load());
	const float hk = std::min(0.6f, hurt * 0.6f);
	const bool light_on = a->light_mode != 0;
	const bool lighting = a->fx_effect && light_on;
	gs_eparam_t *fx_img = a->fx_effect ? gs_effect_get_param_by_name(a->fx_effect, "image") : nullptr;
	gs_eparam_t *fx_tint_p = a->fx_effect ? gs_effect_get_param_by_name(a->fx_effect, "tint") : nullptr;
	gs_eparam_t *fx_flash_p = a->fx_effect ? gs_effect_get_param_by_name(a->fx_effect, "flash") : nullptr;
	gs_eparam_t *fx_glint_p = a->fx_effect ? gs_effect_get_param_by_name(a->fx_effect, "glint_amount") : nullptr;
	gs_eparam_t *fx_time_p = a->fx_effect ? gs_effect_get_param_by_name(a->fx_effect, "glint_time") : nullptr;
	gs_effect_t *cur_eff = eff;
	gs_eparam_t *cur_tint_p = nullptr;
	float cur_base[3] = {1.f, 1.f, 1.f};

	auto bind = [&](gs_texture_t *tx, bool foil, float r = 1.f, float g = 1.f, float b = 1.f) {
		// Always use the avatar texture shader when available. Besides tinting,
		// it alpha-discards fully transparent texels so invisible parts of an
		// outer skin/armor texture cannot occlude geometry behind them.
		const bool use_fx = a->fx_effect != nullptr;
		if (!use_fx) {
			cur_eff = eff;
			cur_tint_p = nullptr;
			gs_eparam_t *im = gs_effect_get_param_by_name(eff, "image");
			gs_effect_set_texture(im, tx);
			gs_effect_set_next_sampler(im, a->sampler);
			return;
		}
		cur_eff = a->fx_effect;
		cur_tint_p = fx_tint_p;
		cur_base[0] = r * (1.f - hk);
		cur_base[1] = g * (1.f - hk);
		cur_base[2] = b * (1.f - hk);
		gs_effect_set_texture(fx_img, tx);
		vec4 tc, fc;
		vec4_set(&tc, cur_base[0], cur_base[1], cur_base[2], 1.f);
		vec4_set(&fc, hk, 0.f, 0.f, 0.f);
		gs_effect_set_vec4(fx_tint_p, &tc);
		gs_effect_set_vec4(fx_flash_p, &fc);
		gs_effect_set_float(fx_glint_p, foil ? 0.6f : 0.f);
		gs_effect_set_float(fx_time_p, a->t);
	};

	auto lit_dir = [&](const matrix4 &m, V3 c, V3 n, bool &back) -> float {
		vec3 p0, p1, t0, t1, nv;
		vec3_set(&p0, c.x, c.y, c.z);
		vec3_set(&p1, c.x + n.x, c.y + n.y, c.z + n.z);
		vec3_transform(&t0, &p0, &m);
		vec3_transform(&t1, &p1, &m);
		vec3_sub(&nv, &t1, &t0);
		vec3_norm(&nv, &nv);
		back = vec3_dot(&nv, &t0) >= 0.f;
		return light_shade(a, nv);
	};

	auto box = [&](float ux, float uy, float w, float h, float d, float cx, float cy, float cz, float inf, bool mir, bool voxel, int r0, int rn, bool two_pass = false) {
		const bool vox = voxel && a->skin_layers;
		auto draw_mask = [&](int mask) {
			gs_render_start(true);
			if (vox) {
				g_emit_mask = mask;
				emit_voxel_box(*cur_ti, a->overlay_alpha, ux, uy, w, h, d, {cx, cy, cz}, inf, a->layer_depth, mir, r0, rn);
				g_emit_mask = 63;
			} else {
				emit_box(*cur_ti, ux, uy, w, h, d, {cx, cy, cz}, inf, mir, r0, rn, mask);
			}
			gs_vertbuffer_t *vb = gs_render_save();
			if (!vb) return;
			gs_load_vertexbuffer(vb);
			gs_draw(GS_TRIS, 0, 0);
			gs_vertexbuffer_destroy(vb);
		};
		const bool shade_on = lighting && cur_tint_p;
		const bool order_on = two_pass && !vox;
		if (!shade_on && !order_on) {
			draw_mask(63);
			return;
		}

		const int rows = rn < 0 ? (int)h - r0 : rn;
		const float hx = w * 0.5f + inf, hy = h * 0.5f + inf, hz = d * 0.5f + inf;
		const float unit = (hy * 2.f) / h;
		const float ytop = cy + hy - (float)r0 * unit;
		const float ybot = cy + hy - (float)(r0 + rows) * unit;
		const float ymid = (ytop + ybot) * 0.5f;
		const V3 nrm[6] = {{0, 0, 1}, {0, 0, -1}, {0, 1, 0}, {0, -1, 0}, {-1, 0, 0}, {1, 0, 0}};
		const V3 ctr[6] = {{cx, ymid, cz + hz}, {cx, ymid, cz - hz}, {cx, ytop, cz},
						   {cx, ybot, cz},      {cx - hx, ymid, cz}, {cx + hx, ymid, cz}};
		matrix4 m;
		gs_matrix_get(&m);
		bool back[6];
		float shade[6];
		for (int i = 0; i < 6; ++i) shade[i] = lit_dir(m, ctr[i], nrm[i], back[i]);

		int order[6];
		int n = 0;
		for (int i = 0; i < 6; ++i)
			if (order_on && back[i]) order[n++] = i;
		for (int i = 0; i < 6; ++i)
			if (!(order_on && back[i])) order[n++] = i;

		for (int k = 0; k < 6; ++k) {
			const int i = order[k];
			if (shade_on) {
				vec4 tc;
				vec4_set(&tc, cur_base[0] * shade[i], cur_base[1] * shade[i], cur_base[2] * shade[i], 1.f);
				gs_effect_set_vec4(cur_tint_p, &tc);
				gs_effect_update_params(cur_eff);
			}
			draw_mask(1 << i);
		}
	};

	auto seg = [&](float ux, float uy, float w, float d, float inf, bool mir, bool voxel, float bend, float roll, bool two_pass = false) {
		box(ux, uy, w, 12.f, d, 0.f, -6.f, 0.f, inf, mir, voxel, 0, 6, two_pass);
		gs_matrix_push();
		gs_matrix_translate3f(0.f, -6.f, 0.f);
		gs_matrix_rotaa4f(1.f, 0.f, 0.f, bend);
		gs_matrix_rotaa4f(0.f, 0.f, 1.f, roll);
		box(ux, uy, w, 12.f, d, 0.f, 0.f, 0.f, inf, mir, voxel, 6, 6, two_pass);
		gs_matrix_pop();
	};

	auto reset_fx_params = [&]() {
		if (!a->fx_effect) return;
		vec4 zero;
		vec4_zero(&zero);
		gs_effect_set_vec4(fx_flash_p, &zero);
		gs_effect_set_float(fx_glint_p, 0.f);
	};

	bind(a->skin_texture, false);

	auto parts = [&](int ov) {
		// The flat outer layer sits 0.25 units beyond the base skin.
		// Voxel mode uses the original body dimensions and its own extrusion depth.
		float inf = (ov && !a->skin_layers) ? 0.25f : 0.f;
		float uo = ov ? 16.f : 0.f;
		const bool tp = ov != 0 && !a->skin_layers;
		root_in();

		gs_matrix_push();
		gs_matrix_translate3f(-2.f, 12.f, 0.f);
		gs_matrix_rotaa4f(0.f, 1.f, 0.f, -P.legy);
		gs_matrix_rotaa4f(1.f, 0.f, 0.f, P.legx + P.lsr);
		seg(0, 16 + uo, 4, 4, inf, false, ov != 0, P.knr, 0.f, tp);
		gs_matrix_pop();

		gs_matrix_push();
		gs_matrix_translate3f(2.f, 12.f, 0.f);
		gs_matrix_rotaa4f(0.f, 1.f, 0.f, P.legy);
		gs_matrix_rotaa4f(1.f, 0.f, 0.f, P.legx + P.lsl);
		if (modern) seg(ov ? 0 : 16, 48, 4, 4, inf, false, ov != 0, P.knl, 0.f, tp);
		else seg(0, 16, 4, 4, inf, true, ov != 0, P.knl, 0.f, tp);
		gs_matrix_pop();

		upper_in();
		box(16, 16 + uo, 8, 12, 4, 0, 18, 0, inf, false, ov != 0, 0, -1, tp);

		gs_matrix_push();
		gs_matrix_translate3f(-4.f - aw / 2.f, 24.f, 0.f);
		gs_matrix_rotaa4f(1.f, 0.f, 0.f, rarm);
		gs_matrix_rotaa4f(0.f, 0.f, 1.f, P.arz + 0.03f);
		seg(40, 16 + uo, aw, 4, inf, false, ov != 0, relbow, P.fzr, tp);
		gs_matrix_pop();

		gs_matrix_push();
		gs_matrix_translate3f(4.f + aw / 2.f, 24.f, 0.f);
		gs_matrix_rotaa4f(1.f, 0.f, 0.f, larm);
		gs_matrix_rotaa4f(0.f, 0.f, 1.f, P.alz - 0.03f);
		if (modern) seg(ov ? 48 : 32, 48, aw, 4, inf, false, ov != 0, lelbow, P.fzl, tp);
		else seg(40, 16, aw, 4, inf, true, ov != 0, lelbow, P.fzl, tp);
		gs_matrix_pop();

		head_in();
		box(ov ? 32 : 0, 0, 8, 8, 8, 0, 4, 0, 0.f, false, ov != 0, 0, -1, tp);
		gs_matrix_pop();

		gs_matrix_pop();
		gs_matrix_pop();
	};

	auto armor_draw = [&](int slot) {
		gs_texture_t *tx = a->armor_tex[slot];
		if (!tx) return;
		const TexInfo ati = {(float)a->armor_w[slot], (float)a->armor_h[slot], (float)a->armor_w[slot] / 64.f};
		cur_ti = &ati;
		bind(tx, a->foil[slot]);
		const float oi = 1.0f;
		const float li = 0.8f;
		while (gs_effect_loop(cur_eff, "Draw")) {
			root_in();
			if (slot == 2 || slot == 3) {
				const float inf = slot == 2 ? li : oi;
				gs_matrix_push();
				gs_matrix_translate3f(-2.f, 12.f, 0.f);
				gs_matrix_rotaa4f(0.f, 1.f, 0.f, -P.legy);
				gs_matrix_rotaa4f(1.f, 0.f, 0.f, P.legx + P.lsr);
				seg(0, 16, 4, 4, inf, false, false, P.knr, 0.f, true);
				gs_matrix_pop();

				gs_matrix_push();
				gs_matrix_translate3f(2.f, 12.f, 0.f);
				gs_matrix_rotaa4f(0.f, 1.f, 0.f, P.legy);
				gs_matrix_rotaa4f(1.f, 0.f, 0.f, P.legx + P.lsl);
				seg(0, 16, 4, 4, inf, true, false, P.knl, 0.f, true);
				gs_matrix_pop();
			}
			upper_in();
			if (slot == 1 || slot == 2) box(16, 16, 8, 12, 4, 0, 18, 0, slot == 1 ? oi : li, false, false, 0, -1, true);
			if (slot == 1) {
				gs_matrix_push();
				gs_matrix_translate3f(-4.f - aw / 2.f, 24.f, 0.f);
				gs_matrix_rotaa4f(1.f, 0.f, 0.f, rarm);
				gs_matrix_rotaa4f(0.f, 0.f, 1.f, P.arz + 0.03f);
				seg(40, 16, aw, 4, oi, false, false, relbow, P.fzr, true);
				gs_matrix_pop();

				gs_matrix_push();
				gs_matrix_translate3f(4.f + aw / 2.f, 24.f, 0.f);
				gs_matrix_rotaa4f(1.f, 0.f, 0.f, larm);
				gs_matrix_rotaa4f(0.f, 0.f, 1.f, P.alz - 0.03f);
				seg(40, 16, aw, 4, oi, true, false, lelbow, P.fzl, true);
				gs_matrix_pop();
			}
			if (slot == 0) {
				head_in();
				box(0, 0, 8, 8, 8, 0, 4, 0, oi, false, false, 0, -1, true);
				gs_matrix_pop();
			}
			gs_matrix_pop();
			gs_matrix_pop();
		}
		cur_ti = &ti;
	};

	auto held_draw = [&]() {
		for (int slot = 0; slot < 2; ++slot) {
			const HeldItem &hi = a->held[slot];
			if (hi.mode == 0 || (hi.mode != 5 && !hi.tex)) continue;
			const bool left = slot == 1;
			const float sd = left ? -1.f : 1.f;
			const bool vanilla = a->held_style == 1;
			// Crossbows use the vanilla 16x16 model-space sprite mesh even when
			// the avatar is using the custom held-item style. This keeps the
			// vanilla hand transform and the voxel mesh in the same coordinate space.
			const bool vanillaMesh = vanilla || hi.name == "crossbow";
			if (hi.mode == 5 && hi.is3D) {
				struct FaceRef { const ModelElement *el; std::string side; const ModelFace *face; gs_texture_t *tex; };
				std::vector<FaceRef> faces;
				for (const ModelElement &el : hi.elements) for (const auto &fk : el.faces) {
					gs_texture_t *tx = (fk.second.texture == "#avatar_skin" || hi.useAvatarSkin)
						? a->skin_texture
						: model_texture(const_cast<HeldItem &>(hi), fk.second.texture, a->item_dir);
					if (tx) faces.push_back({&el,fk.first,&fk.second,tx});
				}
				for (const FaceRef &fr : faces) {
					bind(fr.tex, a->foil[4 + slot], hi.tint[0], hi.tint[1], hi.tint[2]);
					while (gs_effect_loop(cur_eff, "Draw")) {
						root_in(); upper_in();
						gs_matrix_translate3f(-sd * (4.f + aw / 2.f), 24.f, 0.f);
						gs_matrix_rotaa4f(1.f,0.f,0.f,left?larm:rarm);
						gs_matrix_rotaa4f(0.f,0.f,1.f,left?P.alz-0.03f:P.arz+0.03f);
						gs_matrix_translate3f(0.f,-6.f,0.f);
						gs_matrix_rotaa4f(1.f,0.f,0.f,left?lelbow:relbow);
						gs_matrix_rotaa4f(0.f,0.f,1.f,left?P.fzl:P.fzr);
						HeldDisp dp=held_disp(2,hi.name);float rx=dp.rx,ry=dp.ry,rz=dp.rz,tx=dp.tx,ty=dp.ty,tz=dp.tz,sx=dp.s,sy=dp.s,sz=dp.s;
						const char *displayKey=left?"thirdperson_lefthand":"thirdperson_righthand";
						auto dit=hi.display.find(displayKey);if(dit==hi.display.end())dit=hi.display.find("thirdperson_righthand");
						if(dit!=hi.display.end()){const DisplayTransform &d=dit->second;rx=d.rotation[0];ry=d.rotation[1];rz=d.rotation[2];tx=d.translation[0]*(0.375f/16.f);ty=d.translation[1]*(0.375f/16.f);tz=d.translation[2]*(0.375f/16.f);sx=d.scale[0];sy=d.scale[1];sz=d.scale[2];}
						const float deg=kPi/180.f;
						gs_matrix_rotaa4f(1.f,0.f,0.f,kPi);gs_matrix_translate3f(0.f,-4.f,0.f);
						gs_matrix_rotaa4f(1.f,0.f,0.f,-kPi*0.5f);gs_matrix_rotaa4f(0.f,1.f,0.f,kPi);
						gs_matrix_translate3f(sd*1.f,2.f,-10.f);gs_matrix_translate3f(sd*tx,ty,tz);
						// OBS matrix calls post-multiply. Call Y, X, Z so vertices
						// receive Minecraft's Z -> X -> Y display rotation order.
						gs_matrix_rotaa4f(0.f,1.f,0.f,sd*ry*deg);gs_matrix_rotaa4f(1.f,0.f,0.f,rx*deg);gs_matrix_rotaa4f(0.f,0.f,1.f,sd*rz*deg);
						gs_matrix_scale3f(sx*0.375f,sy*0.375f,sz*0.375f);
						if (hi.hasItemTransform) {
							const DisplayTransform &it = hi.itemTransform;
						gs_matrix_translate3f(sd*it.translation[0]*(0.375f/16.f), it.translation[1]*(0.375f/16.f), it.translation[2]*(0.375f/16.f));
						gs_matrix_rotaa4f(0.f,1.f,0.f,sd*it.rotation[1]*deg);
						gs_matrix_rotaa4f(1.f,0.f,0.f,it.rotation[0]*deg);
						gs_matrix_rotaa4f(0.f,0.f,1.f,sd*it.rotation[2]*deg);
						gs_matrix_scale3f(it.scale[0],it.scale[1],it.scale[2]);
						}
						// emit_model_face() already centres 0..16 model coordinates
						// around the item origin. A second -8 offset displaces every model.
						gs_render_start(true);emit_model_face(*fr.el,fr.side,*fr.face);
						gs_vertbuffer_t *vb=gs_render_save();if(vb){gs_load_vertexbuffer(vb);gs_draw(GS_TRIS,0,0);gs_vertexbuffer_destroy(vb);}
						gs_matrix_pop();gs_matrix_pop();
					}
				}
				continue;
			}
			const int parts_n = hi.mode == 3 ? 3 : 1;
			for (int cp = 0; cp < parts_n; ++cp) {
				gs_texture_t *tx = cp == 1 ? hi.top : (cp == 2 ? hi.bottom : hi.tex);
				float r=hi.tint[0],g=hi.tint[1],b=hi.tint[2];
				if(hi.mode==3&&cp==1&&hi.tint_top){r=0.47f;g=0.74f;b=0.27f;}
				bind(tx,a->foil[4+slot],r,g,b);
				if(light_on&&cur_tint_p){vec4 tc;vec4_set(&tc,cur_base[0]*0.9f,cur_base[1]*0.9f,cur_base[2]*0.9f,1.f);gs_effect_set_vec4(cur_tint_p,&tc);}
				while(gs_effect_loop(cur_eff,"Draw")){
					root_in();upper_in();gs_matrix_translate3f(-sd*(4.f+aw/2.f),24.f,0.f);
					gs_matrix_rotaa4f(1.f,0.f,0.f,left?larm:rarm);gs_matrix_rotaa4f(0.f,0.f,1.f,left?P.alz-0.03f:P.arz+0.03f);
					gs_matrix_translate3f(0.f,-6.f,0.f);gs_matrix_rotaa4f(1.f,0.f,0.f,left?lelbow:relbow);gs_matrix_rotaa4f(0.f,0.f,1.f,left?P.fzl:P.fzr);
					if(vanilla||hi.mode==4||hi.name=="crossbow"||hi.name=="trident"){const HeldDisp dp=held_disp(hi.mode,hi.name);const float dptz=(hi.mode==4&&left)?12.f:dp.tz;const float deg=kPi/180.f;gs_matrix_rotaa4f(1.f,0.f,0.f,kPi);gs_matrix_translate3f(0.f,-4.f,0.f);gs_matrix_rotaa4f(1.f,0.f,0.f,-kPi*0.5f);gs_matrix_rotaa4f(0.f,1.f,0.f,kPi);gs_matrix_translate3f(sd*1.f,2.f,-10.f);gs_matrix_translate3f(sd*dp.tx,dp.ty,dptz);gs_matrix_rotaa4f(1.f,0.f,0.f,dp.rx*deg);gs_matrix_rotaa4f(0.f,1.f,0.f,sd*dp.ry*deg);gs_matrix_rotaa4f(0.f,0.f,1.f,sd*dp.rz*deg);gs_matrix_scale3f(dp.s,dp.s,dp.s);gs_matrix_translate3f(-8.f,-8.f,-8.f);}else if(hi.mode==3)gs_matrix_translate3f(0.f,-3.f,3.f);else{gs_matrix_translate3f(0.f,-5.f,1.f);if(hi.mode==1)gs_matrix_rotaa4f(1.f,0.f,0.f,0.9f);}
					gs_render_start(true);if(hi.mode==4)emit_shield(hi);else if(hi.mode==3)emit_item_cube(cp,vanilla);else if(hi.mode==1)emit_item_voxels(hi,13.6f,0.2f,0.8f,vanillaMesh);else emit_item_voxels(hi,8.8f,0.5f,0.7f,vanillaMesh);
					gs_vertbuffer_t *vb=gs_render_save();if(vb){gs_load_vertexbuffer(vb);gs_draw(GS_TRIS,0,0);gs_vertexbuffer_destroy(vb);}gs_matrix_pop();gs_matrix_pop();
				}
			}
		}
	};

	while (gs_effect_loop(cur_eff, "Draw")) parts(0);

	gs_effect_t *solid = obs_get_base_effect(OBS_EFFECT_SOLID);
	gs_eparam_t *cp = gs_effect_get_param_by_name(solid, "color");
	vec4 tone, ecol, mcol, bcol, white;
	vec4_set(&tone, a->tone[0], a->tone[1], a->tone[2], 1.f);
	vec4_set(&white, 0.96f, 0.96f, 0.96f, 1.f);
	ecol = color_from(a->eye_color);
	mcol = color_from(a->mouth_color);
	bcol = color_from(a->blink_color);

	while (gs_effect_loop(solid, "Solid")) {
		root_in();
		upper_in();
		head_in();

		float fshade = 1.f;
		if (light_on) {
			matrix4 hm;
			gs_matrix_get(&hm);
			bool hback = false;
			fshade = lit_dir(hm, {0.f, 4.f, 4.f}, {0.f, 0.f, 1.f}, hback);
		}
		const float fk1 = (1.f - hk) * fshade;

		int n = 0;
		auto rectz = [&](float c0, float r0, float c1, float r1, const vec4 &col, float z) {
			vec4 cc = col;
			cc.x = cc.x * fk1 + hk;
			cc.y = cc.y * fk1;
			cc.z = cc.z * fk1;
			solid_rect(cp, cc, -4.f + c0, 8.f - r0, -4.f + c1, 8.f - r1, z + 0.002f * n++);
		};
		auto rect = [&](float c0, float r0, float c1, float r1, const vec4 &col) {
			rectz(c0, r0, c1, r1, col, 4.02f);
		};
		auto fcell = [&](int r, int c) {
			vec4 v;
			vec4_set(&v, a->facepx[r][c][0], a->facepx[r][c][1], a->facepx[r][c][2], 1.f);
			return v;
		};
		auto cell = [&](int r, int c, const vec4 &col) { rect((float)c, (float)r, c + 1.f, r + 1.f, col); };

		int pose_now = a->sitting ? 1 : a->pose;
		bool blink = a->blink_left > 0.f;
		bool dozing = pose_now == 8;
		bool cl[2] = {blink || dozing, blink || dozing || a->expression == 7};

		const uint8_t(*m)[8] = a->fmap;
		const bool mapOn = a->face_mode == 1;

		// Where each eye is: the face map's eye cells when it has them, the simple sliders otherwise.
		// Each side decides on its own, so a map with only one eye painted still works.
		Box mb[2];
		int mouthCells = 0;
		if (mapOn) {
			for (int r = 0; r < 8; r++) {
				for (int c = 0; c < 8; c++) {
					int f = m[r][c];
					int side = (f == 1 || f == 7) ? 0 : ((f == 2 || f == 8) ? 1 : -1);
					if (side >= 0) {
						Box &b = mb[side];
						b.c0 = std::min(b.c0, (float)c);
						b.r0 = std::min(b.r0, (float)r);
						b.c1 = std::max(b.c1, c + 1.f);
						b.r1 = std::max(b.r1, r + 1.f);
						b.ok = true;
					}
					if (f == 5) mouthCells++;
				}
			}
		}
		const float sew = (float)a->eye_w;
		const float seh = (float)a->eye_h;
		Box eb[2];
		bool fromMap[2];
		for (int side = 0; side < 2; side++) {
			fromMap[side] = mapOn && mb[side].ok;
			if (fromMap[side]) {
				eb[side] = mb[side];
			} else {
				float ex = side == 0 ? (float)a->eye_inset : 8.f - (float)a->eye_inset - sew;
				eb[side].c0 = ex;
				eb[side].r0 = (float)a->eye_row;
				eb[side].c1 = ex + sew;
				eb[side].r1 = (float)a->eye_row + seh;
				eb[side].ok = true;
			}
		}

		// Eyes. The eye style (Dots, Wide, Happy...) works on top of either source, and the
		// pupils glance around in both.
		auto gshift = [](float lo, float hi, int g) -> float {
			return std::clamp((float)g * 0.5f, -lo, 2.f - hi);
		};
		for (int side = 0; side < 2; side++) {
			const Box &b = eb[side];
			const float sx = (b.c1 - b.c0) / 2.f;
			const float sy = (b.r1 - b.r0) / 2.f;
			const int fe = side == 0 ? 1 : 2;
			const int fp = side == 0 ? 7 : 8;
			auto er = [&](float x0, float y0, float x1, float y1, const vec4 &col) {
				rect(b.c0 + x0 * sx, b.r0 + y0 * sy, b.c0 + x1 * sx, b.r0 + y1 * sy, col);
			};

			if (cl[side]) {
				if (fromMap[side] && a->eye_type == 0) {
					for (int r = 0; r < 8; r++)
						for (int c = 0; c < 8; c++)
							if (m[r][c] == fe || m[r][c] == fp) cell(r, c, bcol);
				} else {
					rect(b.c0, b.r0, b.c1, b.r1, bcol);
				}
				continue;
			}

			if (a->eye_type != 0) {
				rect(b.c0, b.r0, b.c1, b.r1, tone);
				const float dx1 = gshift(0.5f, 1.5f, a->gaze_x);
				const float dy1 = gshift(0.5f, 1.5f, a->gaze_y);
				switch (a->eye_type) {
				case 1: er(0.5f + dx1, 0.f, 1.5f + dx1, 2.f, ecol); break;
				case 2: er(0.f, 0.f, 2.f, 2.f, white); er(0.5f + dx1, 0.5f + dy1, 1.5f + dx1, 1.5f + dy1, ecol); break;
				case 3: er(0.f, 0.5f, 2.f, 1.f, ecol); er(0.f, 1.f, 0.5f, 1.5f, ecol);
					er(1.5f, 1.f, 2.f, 1.5f, ecol); break;
				case 4: er(0.f, 1.f, 2.f, 2.f, white); er(0.5f + dx1, 1.f, 1.5f + dx1, 2.f, ecol);
					er(0.f, 0.75f, 2.f, 1.f, ecol); break;
				case 5: er(0.f, 0.f, 0.5f, 0.5f, ecol); er(1.5f, 0.f, 2.f, 0.5f, ecol);
					er(0.75f, 0.75f, 1.25f, 1.25f, ecol);
					er(0.f, 1.5f, 0.5f, 2.f, ecol); er(1.5f, 1.5f, 2.f, 2.f, ecol); break;
				case 6: er(0.f, 1.f, 2.f, 1.5f, ecol); break;
				default: break;
				}
				continue;
			}

			// Skin eyes: only the face map can slide pupils around.
			if (!fromMap[side] || (a->gaze_x == 0 && a->gaze_y == 0)) continue;
			std::vector<std::pair<int, int>> pc;
			for (int r = 0; r < 8; r++)
				for (int c = 0; c < 8; c++)
					if (m[r][c] == fp) pc.push_back({r, c});
			if (pc.empty()) continue;
			auto inside = [&](int r, int c) {
				return r >= 0 && r < 8 && c >= 0 && c < 8 && (m[r][c] == fe || m[r][c] == fp);
			};
			int cand[3][2] = {{a->gaze_x, a->gaze_y}, {a->gaze_x, 0}, {0, a->gaze_y}};
			int sxs = 0, sys = 0;
			for (auto &cd : cand) {
				bool ok = true;
				for (auto &p : pc) if (!inside(p.first + cd[1], p.second + cd[0])) { ok = false; break; }
				if (ok) { sxs = cd[0]; sys = cd[1]; break; }
			}
			if (!sxs && !sys) continue;
			vec4 wcol = tone;
			for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) if (m[r][c] == fe) wcol = fcell(r, c);
			for (auto &p : pc) cell(p.first, p.second, wcol);
			for (auto &p : pc) cell(p.first + sys, p.second + sxs, fcell(p.first, p.second));
		}

		// Brows only exist in the face map.
		if (mapOn && a->brow_up) {
			for (int r = 0; r < 8; r++)
				for (int c = 0; c < 8; c++)
					if (m[r][c] == 3 || m[r][c] == 4) cell(r, c, r > 0 ? fcell(r - 1, c) : tone);
			for (int r = 1; r < 8; r++)
				for (int c = 0; c < 8; c++)
					if (m[r][c] == 3 || m[r][c] == 4) cell(r - 1, c, fcell(r, c));
		}

		// Mouth: the map's mouth cells when it has them (and you have not forced the bar),
		// otherwise the simple bar.
		const bool useCells = mapOn && a->mouth_style != 1 && mouthCells > 0;
		float mw = a->mouth_w;
		float mx0 = 4.f - mw / 2.f;
		float mbase = (float)a->mouth_row + a->mouth_offset;
		float closed_h = 0.5f;
		auto mouth_span = [&](float h, float &top, float &bot) {
			switch (a->mouth_open_mode) {
			case 0: top = mbase; bot = mbase + h; break;
			case 2: top = mbase + closed_h - h; bot = mbase + closed_h; break;
			default: top = mbase + closed_h * 0.5f - h * 0.5f;
				 bot = mbase + closed_h * 0.5f + h * 0.5f; break;
			}
			top = std::max(0.f, top);
			bot = std::min(8.f, bot);
		};
		if (a->mouth_on) {
			if (useCells) {
				vec4 tongue; vec4_set(&tongue, 0.7f, 0.25f, 0.3f, 1.f);
				if (open > 0.12f)
					for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++)
						if (m[r][c] == 5) cell(r, c, mcol);
				if (open > 0.55f)
					for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++)
						if (m[r][c] == 6) cell(r, c, tongue);
			} else if (open > 0.1f) {
				float mh = closed_h + open * (a->mouth_h - closed_h);
				float mt, mb2;
				mouth_span(mh, mt, mb2);
				rect(mx0, mt, mx0 + mw, mb2, mcol);
			}
		}

		if (a->guides) {
			if (mapOn) {
				static const float gc[8][3] = {{1.f, 0.3f, 0.6f}, {0.3f, 0.6f, 1.f}, {1.f, 0.8f, 0.2f},
							       {0.7f, 0.5f, 1.f}, {0.f, 1.f, 1.f}, {0.2f, 1.f, 0.4f},
							       {1.f, 0.5f, 0.1f}, {0.4f, 0.9f, 1.f}};
				for (int r = 0; r < 8; r++)
					for (int c = 0; c < 8; c++)
						if (m[r][c] >= 1 && m[r][c] <= 8) {
							vec4 g; int f = m[r][c] - 1;
							vec4_set(&g, gc[f][0], gc[f][1], gc[f][2], 0.55f);
							rectz((float)c, (float)r, c + 1.f, r + 1.f, g, 4.05f);
						}
			}
			vec4 g1, g2;
			vec4_set(&g1, 1.f, 0.f, 1.f, 0.55f);
			vec4_set(&g2, 0.f, 1.f, 1.f, 0.55f);
			for (int s = 0; s < 2; s++)
				if (!fromMap[s]) rectz(eb[s].c0, eb[s].r0, eb[s].c1, eb[s].r1, g1, 4.05f);
			if (!useCells) {
				float gt, gb;
				mouth_span(a->mouth_h, gt, gb);
				rectz(mx0, gt, mx0 + mw, gb, g2, 4.05f);
			}
		}

		{
			int E = a->expression;
			if (E == 1) {
				vec4 blush; vec4_set(&blush, 240.f / 255.f, 138.f / 255.f, 160.f / 255.f, 1.f);
				for (int s = 0; s < 2; s++) {
					if (!eb[s].ok) continue;
					rect(eb[s].c0, eb[s].r1 - 1.f, eb[s].c0 + 1.f, eb[s].r1, blush);
					if (eb[s].c0 + 1.f < eb[s].c1)
						rect(eb[s].c0 + 1.f, eb[s].r1 - 1.f, eb[s].c0 + 2.f, eb[s].r1, blush);
				}
			}
			if (E == 3) {
				vec4 tl, td;
				vec4_set(&tl, 185.f / 255.f, 213.f / 255.f, 255.f / 255.f, 1.f);
				vec4_set(&td, 77.f / 255.f, 148.f / 255.f, 232.f / 255.f, 1.f);
				for (int s = 0; s < 2; s++) {
					if (!eb[s].ok) continue;
					float col = s == 1 ? eb[s].c1 - 1.f : eb[s].c0;
					int nc = 1 + ((int)(t * 3.f) % 3);
					rect(col, eb[s].r1, col + 1.f, eb[s].r1 + 1.f, tl);
					for (int i = 1; i < nc; i++) rect(col, eb[s].r1 + i, col + 1.f, eb[s].r1 + i + 1.f, td);
				}
			}
			if (E == 6) {
				vec4 tp; vec4_set(&tp, 140.f / 255.f, 106.f / 255.f, 140.f / 255.f, 1.f);
				for (int s = 0; s < 2; s++)
					if (eb[s].ok) rect(eb[s].c0, eb[s].r1, eb[s].c1, eb[s].r1 + 1.f, tp);
			}
			if (E == 2) {
				vec4 sl, sd;
				vec4_set(&sl, 185.f / 255.f, 199.f / 255.f, 218.f / 255.f, 1.f);
				vec4_set(&sd, 77.f / 255.f, 148.f / 255.f, 232.f / 255.f, 1.f);
				int rr = -2 + ((int)(t * 2.f) % 2);
				rect(7.f, (float)rr, 8.f, (float)(rr + 1), sl);
				rect(7.f, (float)(rr + 1), 8.f, (float)(rr + 2), sd);
				rect(7.f, (float)(rr + 2), 8.f, (float)(rr + 3), sd);
			}
			if (E == 4) {
				vec4 red;
				if ((int)(t * 4.f) % 2) vec4_set(&red, 208.f / 255.f, 32.f / 255.f, 32.f / 255.f, 1.f);
				else vec4_set(&red, 1.f, 59.f / 255.f, 59.f / 255.f, 1.f);
				static const char *pat[5] = {"XX.XX", "X...X", ".....", "X...X", "XX.XX"};
				for (int y = 0; y < 5; y++)
					for (int x = 0; x < 5; x++)
						if (pat[y][x] == 'X')
							rect(7.f + x, -3.f + y, 8.f + x, -2.f + y, red);
			}
			if (E == 5) {
				vec4 gl, gd;
				vec4_set(&gl, 43.f / 255.f, 27.f / 255.f, 78.f / 255.f, 1.f);
				vec4_set(&gd, 59.f / 255.f, 42.f / 255.f, 102.f / 255.f, 1.f);
				rect(-1.f, -1.f, 9.f, 0.f, gl);
				rect(-1.f, 0.f, 9.f, 1.f, gl);
				int tt2 = (int)(t * 2.f);
				for (int c = 0; c < 8; c += 2) {
					int len = 1 + ((c * 7 + tt2) % 3);
					for (int i = 1; i <= len; i++)
						rect((float)c, (float)i, (float)(c + 1), (float)(i + 1), gd);
				}
			}
		}

		gs_matrix_pop();
		gs_matrix_pop();
		gs_matrix_pop();
	}

	/* Minecraft-style cape: a 10x16x1 cuboid with the standard 64x32
	 * cape atlas.  The rear panel uses (1,1)-(11,17), the lining uses
	 * (12,1)-(22,17), and the narrow strips wrap the four edges. */
	if (a->cape_enabled && a->cape_texture) {
		gs_matrix_push();
		root_in();
		upper_in();
		// Pivot at the shoulder line.  The cape's inner face sits 0.35 units
		// behind the torso, so even the full 1-unit thickness stays outside it.
		gs_matrix_translate3f(0.f, 24.0f, -2.35f - (a->armor_tex[1] ? 0.9f : 0.f));
		gs_matrix_rotaa4f(1.f, 0.f, 0.f, a->cape_spring.x);
		bind(a->cape_texture, false);
		if (light_on && cur_tint_p) {
			vec4 tc;
			vec4_set(&tc, cur_base[0] * 0.9f, cur_base[1] * 0.9f, cur_base[2] * 0.9f, 1.f);
			gs_effect_set_vec4(cur_tint_p, &tc);
		}
		while (gs_effect_loop(cur_eff, "Draw")) {
			const float x0 = -5.0f, x1 = 5.0f;
			const float y0 = -16.0f, y1 = 0.0f;
			const float z0 = -1.0f, z1 = 0.0f;
			auto uv = [](float px, float py) {
				return std::pair<float, float>(px / 64.0f, py / 32.0f);
			};
			auto face = [&](V3 a0, V3 b0, V3 c0, V3 d0,
					float u, float v, float w, float h) {
				auto p0 = uv(u, v), p1 = uv(u + w, v + h);
				emit_quad(a0, b0, c0, d0, p0.first, p0.second, p1.first, p1.second);
			};
			gs_render_start(true);
			// Outside/rear face, visible when looking at the character's back.
			face({x0,y1,z0}, {x1,y1,z0}, {x1,y0,z0}, {x0,y0,z0}, 1.f, 1.f, 10.f, 16.f);
			// Inside/lining face, visible if the cape swings around.
			face({x1,y1,z1}, {x0,y1,z1}, {x0,y0,z1}, {x1,y0,z1}, 12.f, 1.f, 10.f, 16.f);
			// Top and bottom hems.
			face({x0,y1,z1}, {x1,y1,z1}, {x1,y1,z0}, {x0,y1,z0}, 1.f, 0.f, 10.f, 1.f);
			face({x0,y0,z0}, {x1,y0,z0}, {x1,y0,z1}, {x0,y0,z1}, 11.f, 0.f, 10.f, 1.f);
			// Left and right narrow edge strips.
			face({x0,y1,z0}, {x0,y1,z1}, {x0,y0,z1}, {x0,y0,z0}, 0.f, 1.f, 1.f, 16.f);
			face({x1,y1,z1}, {x1,y1,z0}, {x1,y0,z0}, {x1,y0,z1}, 11.f, 1.f, 1.f, 16.f);
			gs_vertbuffer_t *cape_vb = gs_render_save();
			if (cape_vb) {
				gs_load_vertexbuffer(cape_vb);
				gs_draw(GS_TRIS, 0, 0);
				gs_vertexbuffer_destroy(cape_vb);
			}
		}
		gs_matrix_pop();
		gs_matrix_pop();
		gs_matrix_pop();
	}

	auto draw_particles = [&](float zmin, float zmax) {
		gs_matrix_push();
		gs_matrix_translate3f(0.f, 16.f - 0.5f * P.drop, 0.f);
		gs_matrix_rotaa4f(1.f, 0.f, 0.f, -a->cam_pitch * kPi / 180.f);
		reset_fx_params();
		fx_draw(a, obs_get_base_effect(OBS_EFFECT_DEFAULT), zmin, zmax);
		gs_matrix_pop();
	};

	draw_particles(-1e9f, 0.f);

	// OBS 31.1.1 does not expose a public depth-write toggle. Keep the
	// normal depth state here; transparent overlays need alpha-tested
	// rendering to avoid transparent texels affecting depth.
	if (a->show_outer_layer) {
		bind(a->skin_texture, false);
		while (gs_effect_loop(cur_eff, "Draw")) {
			if (modern) {
				parts(1);
			} else {
				// Legacy 64x32 skins only contain the hat/ head overlay.
				root_in();
				head_in();
				box(32, 0, 8, 8, 8, 0, 4, 0, 0.5f, false, true, 0, -1, true);
				gs_matrix_pop();
				gs_matrix_pop();
			}
		}
	}

	for (int slot = 0; slot < 4; ++slot)
		if (a->armor_tex[slot]) armor_draw(slot);

	// Held items continue with the normal OBS depth state.
	held_draw();

	draw_particles(0.f, 1e9f);

	gs_matrix_pop();
	gs_projection_pop();
}

void sa_render(void *data, gs_effect_t *)
{
	Avatar *a = static_cast<Avatar *>(data);
	if (!a->img_loaded || !a->skin_texture) return;
	if (!a->render) a->render = gs_texrender_create(GS_RGBA, GS_Z24_S8);

	gs_texrender_reset(a->render);
	if (gs_texrender_begin(a->render, a->width, a->height)) {
		vec4 clear;
		vec4_zero(&clear);
		gs_clear(GS_CLEAR_COLOR | GS_CLEAR_DEPTH, &clear, 1.f, 0);
		gs_enable_depth_test(true);
		gs_depth_function(GS_LEQUAL);
		gs_set_cull_mode(GS_NEITHER);
		gs_blend_state_push();
		gs_blend_function_separate(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA, GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
		draw_scene(a);
		gs_blend_state_pop();
		gs_enable_depth_test(false);
		gs_texrender_end(a->render);
	}

	gs_texture_t *tex = gs_texrender_get_texture(a->render);
	if (!tex) return;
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

#include <QCheckBox>
#include <QMouseEvent>
#include <QPainter>
#include <QScrollArea>
#include <functional>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QStandardPaths>
#include <QUrl>

/* ===========================================================================
 *  Dock panel  (Q_OBJECT — needs Qt's moc preprocessor)
 * =========================================================================== */
static const QColor kFaceColours[8] = {
	QColor(255,  77, 154), QColor( 77, 154, 255), QColor(255, 204,  51), QColor(179, 136, 255),
	QColor(  0, 229, 255), QColor( 51, 224, 122), QColor(255, 138,  31), QColor(127, 233, 255)
};

static const char *const kPartNames[8] = {"Right eye", "Left eye", "Right brow", "Left brow",
					  "Mouth", "Wide mouth", "Right pupil", "Left pupil"};

static const char *const kPartHelp[8] = {
	"Right eye: closes when you blink. Paint every pixel of the eye on the left of the screen.",
	"Left eye: closes when you blink. Paint every pixel of the eye on the right of the screen.",
	"Right brow: lifts up one pixel when you get loud.",
	"Left brow: lifts up one pixel when you get loud.",
	"Mouth: these pixels fill in dark while you talk.",
	"Wide mouth: extra pixels that only fill in when you talk loudly.",
	"Right pupil: slides around inside the eye to look left, right, up and down. Paint it on top of the eye area.",
	"Left pupil: slides around inside the eye to look left, right, up and down. Paint it on top of the eye area."
};

static const int kMirrorPart[9] = {0, 2, 1, 4, 3, 5, 6, 8, 7};

class FaceGridWidget : public QWidget {
public:
	std::function<void(int, int, bool)> onPaint;

	explicit FaceGridWidget(QWidget *parent = nullptr) : QWidget(parent)
	{
		setFixedSize(kCell * 8, kCell * 8);
		for (int i = 0; i < 8; ++i) m_lines.append(QString(8, QLatin1Char('.')));
		setCursor(Qt::CrossCursor);
	}

	void SetFace(const QImage &face) { m_face = face; update(); }
	void SetMap(const QStringList &lines) { m_lines = lines; update(); }

protected:
	void paintEvent(QPaintEvent *) override
	{
		QPainter p(this);
		QFont f = p.font();
		f.setBold(true);
		f.setPointSize(11);
		p.setFont(f);
		for (int r = 0; r < 8; ++r) {
			for (int c = 0; c < 8; ++c) {
				QRect rc(c * kCell, r * kCell, kCell, kCell);
				p.fillRect(rc, m_face.isNull() ? QColor(70, 70, 70) : m_face.pixelColor(c, r));
				QChar ch = (r < m_lines.size() && c < m_lines[r].size()) ? m_lines[r][c] : QChar('.');
				int feat = ch.isDigit() ? ch.digitValue() : 0;
				if (feat >= 1 && feat <= 8) {
					QColor col = kFaceColours[feat - 1];
					col.setAlpha(175);
					p.fillRect(rc, col);
					p.setPen(kFaceColours[feat - 1].lightness() > 128 ? Qt::black : Qt::white);
					p.drawText(rc, Qt::AlignCenter, QString::number(feat));
				}
			}
		}
		p.setPen(QColor(0, 0, 0, 80));
		for (int i = 0; i <= 8; ++i) {
			p.drawLine(i * kCell, 0, i * kCell, kCell * 8);
			p.drawLine(0, i * kCell, kCell * 8, i * kCell);
		}
	}

	void mousePressEvent(QMouseEvent *e) override
	{
		m_lastR = m_lastC = -1;
		Paint(e);
	}
	void mouseMoveEvent(QMouseEvent *e) override { Paint(e); }

private:
	static constexpr int kCell = 36;
	QImage m_face;
	QStringList m_lines;
	int m_lastR = -1, m_lastC = -1;

	void Paint(QMouseEvent *e)
	{
		if (!onPaint) return;
		bool right = (e->buttons() & Qt::RightButton) != 0;
		bool left = (e->buttons() & Qt::LeftButton) != 0;
		if (!right && !left) return;
		QPoint pt = e->position().toPoint();
		int c = pt.x() / kCell, r = pt.y() / kCell;
		if (pt.x() < 0 || pt.y() < 0 || r > 7 || c > 7) return;
		if (r == m_lastR && c == m_lastC) return;
		m_lastR = r;
		m_lastC = c;
		onPaint(r, c, right);
	}
};

class SkinAvatarDock : public QWidget {
	Q_OBJECT
public:
	explicit SkinAvatarDock(QWidget *parent = nullptr) : QWidget(parent)
	{
		BuildUi();
		RefreshSourceList();
	}
	~SkinAvatarDock() override = default;

private slots:
	void RefreshSourceList()
	{
		m_loading = true;
		m_sourceCombo->clear();
		struct Ctx { QStringList names; } ctx;
		obs_enum_sources([](void *p, obs_source_t *s) -> bool {
			auto *c = static_cast<Ctx *>(p);
			const char *id = obs_source_get_id(s);
			if (id && std::strcmp(id, kSourceId) == 0) {
				const char *n = obs_source_get_name(s);
				if (n && *n) c->names.append(QString::fromUtf8(n));
			}
			return true;
		}, &ctx);
		for (const QString &n : ctx.names) m_sourceCombo->addItem(n);
		int idx = m_sourceCombo->findText(m_currentSource);
		if (idx >= 0) m_sourceCombo->setCurrentIndex(idx);
		else if (m_sourceCombo->count() > 0) {
			m_sourceCombo->setCurrentIndex(0);
			m_currentSource = m_sourceCombo->itemText(0);
		} else m_currentSource.clear();
		m_loading = false;
		LoadFromSource();
	}

	void OnSourceChanged(int) { if (m_loading) return; m_currentSource = m_sourceCombo->currentText(); LoadFromSource(); }
	void OnResetFace() { m_lines = NormaliseMap(DefaultFaceMap()); WriteMap(); }
	void OnClearFace() { m_lines = NormaliseMap(QString()); WriteMap(); }
	void OnEyeColorClicked()   { PickColour(m_eyeColor,   "eye_color"); }
	void OnBlinkColorClicked() { PickColour(m_blinkColor, "blink_color"); }
	void OnMouthColorClicked() { PickColour(m_mouthColor, "mouth_color"); }
	void OnPoseChanged(int i)  { if (!m_loading) ApplyInt("pose", i); }
	void OnExpressionChanged(int i) { if (!m_loading) ApplyInt("expression", i); }
	void OnFxChanged(int i)    { if (!m_loading) ApplyInt("fx_type", i); }

private:
	QString       m_currentSource;
	QComboBox    *m_sourceCombo   = nullptr;
	QPushButton  *m_refreshButton = nullptr;
	FaceGridWidget *m_grid        = nullptr;
	QPushButton  *m_partBtn[8]    = {};
	QPushButton  *m_eraserBtn     = nullptr;
	QLabel       *m_help          = nullptr;
	QCheckBox    *m_useMap        = nullptr;
	QCheckBox    *m_guides        = nullptr;
	QCheckBox    *m_mirror        = nullptr;
	QStringList   m_lines;
	int           m_part          = 1;
	QPushButton  *m_eyeColorBtn   = nullptr;
	QPushButton  *m_blinkColorBtn = nullptr;
	QPushButton  *m_mouthColorBtn = nullptr;
	QColor        m_eyeColor   = QColor(0x18, 0x18, 0x18);
	QColor        m_blinkColor = QColor(0x18, 0x18, 0x18);
	QColor        m_mouthColor = QColor(0x10, 0x10, 0x28);
	QComboBox    *m_poseCombo = nullptr;
	QComboBox    *m_exprCombo = nullptr;
	QComboBox    *m_fxCombo   = nullptr;
	bool          m_loading   = false;

	static QString DefaultFaceMap()
	{
		return QStringLiteral("........\n........\n........\n........\n"
				      ".17..82.\n........\n..5555..\n...66...");
	}

	static QStringList NormaliseMap(const QString &raw)
	{
		QStringList lines = raw.split(QLatin1Char('\n'));
		while (lines.size() < 8) lines.append(QString(8, QLatin1Char('.')));
		for (int i = 0; i < 8; ++i) {
			if (lines[i].size() < 8) lines[i] += QString(8 - lines[i].size(), QLatin1Char('.'));
			else if (lines[i].size() > 8) lines[i] = lines[i].left(8);
		}
		return lines.mid(0, 8);
	}

	static uint32_t PackColour(const QColor &c)
	{
		return 0xFF000000u | (uint32_t(c.red())) | (uint32_t(c.green()) << 8) | (uint32_t(c.blue()) << 16);
	}

	void BuildUi()
	{
		auto *outer = new QVBoxLayout(this);
		outer->setContentsMargins(0, 0, 0, 0);
		auto *scroll = new QScrollArea(this);
		scroll->setWidgetResizable(true);
		scroll->setFrameShape(QFrame::NoFrame);
		auto *content = new QWidget(scroll);
		scroll->setWidget(content);
		outer->addWidget(scroll);
		auto *root = new QVBoxLayout(content);
		root->setContentsMargins(8, 8, 8, 8);
		root->setSpacing(8);

		auto *srcRow = new QHBoxLayout();
		srcRow->addWidget(new QLabel(tr("Avatar Source:"), this));
		m_sourceCombo = new QComboBox(this);
		m_sourceCombo->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
		srcRow->addWidget(m_sourceCombo);
		m_refreshButton = new QPushButton(tr("\u27F3"), this);
		m_refreshButton->setFixedWidth(28);
		m_refreshButton->setToolTip(tr("Refresh the source list and reload the skin preview"));
		srcRow->addWidget(m_refreshButton);
		root->addLayout(srcRow);
		connect(m_sourceCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
			this, &SkinAvatarDock::OnSourceChanged);
		connect(m_refreshButton, &QPushButton::clicked, this, &SkinAvatarDock::RefreshSourceList);

		auto *faceGroup  = new QGroupBox(tr("Face editor"), this);
		auto *faceLayout = new QVBoxLayout(faceGroup);

		m_useMap = new QCheckBox(tr("Use this face map (simple eyes and mouth fill in anything it leaves empty)"), this);
		faceLayout->addWidget(m_useMap);
		connect(m_useMap, &QCheckBox::toggled, this, [this](bool on) {
			if (!m_loading) ApplyInt("face_mode", on ? 1 : 0);
		});

		faceLayout->addWidget(new QLabel(tr("1. Pick a part"), this));
		auto *partGrid = new QGridLayout();
		partGrid->setSpacing(4);
		for (int i = 0; i < 8; ++i) {
			auto *btn = new QPushButton(QStringLiteral("%1   %2").arg(i + 1).arg(tr(kPartNames[i])), this);
			btn->setCheckable(true);
			btn->setCursor(Qt::PointingHandCursor);
			partGrid->addWidget(btn, i / 2, i % 2);
			m_partBtn[i] = btn;
			connect(btn, &QPushButton::clicked, this, [this, i]() { SetPart(i + 1); });
		}
		m_eraserBtn = new QPushButton(tr("Eraser"), this);
		m_eraserBtn->setCheckable(true);
		partGrid->addWidget(m_eraserBtn, 4, 0, 1, 2);
		connect(m_eraserBtn, &QPushButton::clicked, this, [this]() { SetPart(0); });
		faceLayout->addLayout(partGrid);

		m_help = new QLabel(this);
		m_help->setWordWrap(true);
		m_help->setStyleSheet(QStringLiteral("color:#9aa; font-size:11px;"));
		faceLayout->addWidget(m_help);

		faceLayout->addWidget(new QLabel(tr("2. Click or drag on the face to paint (right-click erases)"), this));
		m_grid = new FaceGridWidget(this);
		m_grid->onPaint = [this](int r, int c, bool erase) { PaintCell(r, c, erase); };
		faceLayout->addWidget(m_grid, 0, Qt::AlignHCenter);

		m_mirror = new QCheckBox(tr("Mirror to the other side of the face"), this);
		m_mirror->setChecked(true);
		faceLayout->addWidget(m_mirror);
		m_guides = new QCheckBox(tr("Show the map on the avatar in OBS"), this);
		faceLayout->addWidget(m_guides);
		connect(m_guides, &QCheckBox::toggled, this, [this](bool on) {
			if (!m_loading) ApplyBool("guides", on);
		});

		auto *toolRow = new QHBoxLayout();
		auto *clearBtn = new QPushButton(tr("Clear all"), this);
		auto *resetBtn = new QPushButton(tr("Reset to default"), this);
		toolRow->addWidget(clearBtn);
		toolRow->addWidget(resetBtn);
		faceLayout->addLayout(toolRow);
		connect(clearBtn, &QPushButton::clicked, this, &SkinAvatarDock::OnClearFace);
		connect(resetBtn, &QPushButton::clicked, this, &SkinAvatarDock::OnResetFace);
		root->addWidget(faceGroup);

		auto *colGroup  = new QGroupBox(tr("Colors"), this);
		auto *colLayout = new QHBoxLayout(colGroup);
		m_eyeColorBtn   = new QPushButton(tr("Eye"), this);
		m_blinkColorBtn = new QPushButton(tr("Blink"), this);
		m_mouthColorBtn = new QPushButton(tr("Mouth"), this);
		colLayout->addWidget(m_eyeColorBtn);
		colLayout->addWidget(m_blinkColorBtn);
		colLayout->addWidget(m_mouthColorBtn);
		root->addWidget(colGroup);
		connect(m_eyeColorBtn,   &QPushButton::clicked, this, &SkinAvatarDock::OnEyeColorClicked);
		connect(m_blinkColorBtn, &QPushButton::clicked, this, &SkinAvatarDock::OnBlinkColorClicked);
		connect(m_mouthColorBtn, &QPushButton::clicked, this, &SkinAvatarDock::OnMouthColorClicked);

		auto *presetGroup = new QGroupBox(tr("Presets"), this);
		auto *presetGrid  = new QGridLayout(presetGroup);
		presetGrid->setColumnStretch(1, 1);
		presetGrid->addWidget(new QLabel(tr("Pose:"), this), 0, 0);
		m_poseCombo = new QComboBox(this);
		m_poseCombo->addItems({tr("Standing"), tr("Sitting"), tr("Wave"), tr("Cheer"), tr("Shrug"),
				       tr("Hands on hips"), tr("Arms crossed"), tr("Thinking"), tr("Dozing"),
				       tr("Lean forward"), tr("Hop"), tr("Float"), tr("Walk"), tr("Run")});
		presetGrid->addWidget(m_poseCombo, 0, 1);
		presetGrid->addWidget(new QLabel(tr("Expression:"), this), 1, 0);
		m_exprCombo = new QComboBox(this);
		m_exprCombo->addItems({tr("None"), tr("Blush"), tr("Sweat drop"), tr("Tears"),
				       tr("Anger mark"), tr("Gloom"), tr("Tired"), tr("Wink")});
		presetGrid->addWidget(m_exprCombo, 1, 1);
		presetGrid->addWidget(new QLabel(tr("Particles:"), this), 2, 0);
		m_fxCombo = new QComboBox(this);
		m_fxCombo->addItems({tr("None"), tr("Rain"), tr("Snow"), tr("Sakura petals"),
				     tr("Autumn leaves"), tr("Embers"), tr("Fireflies"), tr("Bubbles"),
				     tr("Confetti"), tr("Hearts"), tr("Sparkles"), tr("Enchanting glyphs")});
		presetGrid->addWidget(m_fxCombo, 2, 1);
		root->addWidget(presetGroup);
		connect(m_poseCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
			this, &SkinAvatarDock::OnPoseChanged);
		connect(m_exprCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
			this, &SkinAvatarDock::OnExpressionChanged);
		connect(m_fxCombo,   QOverload<int>::of(&QComboBox::currentIndexChanged),
			this, &SkinAvatarDock::OnFxChanged);

		root->addStretch();
		m_lines = NormaliseMap(DefaultFaceMap());
		m_grid->SetMap(m_lines);
		SetPart(1);
		UpdateColorButtons();
	}

	void SetPart(int part)
	{
		m_part = part;
		for (int i = 0; i < 8; ++i) {
			const QColor &col = kFaceColours[i];
			bool on = (part == i + 1);
			QString fg = col.lightness() > 128 ? QStringLiteral("#000") : QStringLiteral("#fff");
			m_partBtn[i]->setChecked(on);
			m_partBtn[i]->setStyleSheet(on
				? QStringLiteral("QPushButton { background:%1; color:%2; border:3px solid #ffffff; padding:4px; font-weight:bold; }")
					.arg(col.name(), fg)
				: QStringLiteral("QPushButton { background:%1; color:#ffffff; border:1px solid %2; padding:4px; }")
					.arg(col.darker(210).name(), col.name()));
		}
		m_eraserBtn->setChecked(part == 0);
		m_help->setText(part >= 1 && part <= 8 ? tr(kPartHelp[part - 1]) : tr("Eraser: clears the pixels you drag over."));
	}

	void PaintCell(int r, int c, bool erase)
	{
		if (m_currentSource.isEmpty()) return;
		int f = erase ? 0 : m_part;
		auto set = [this](int rr, int cc, int ff) {
			m_lines[rr][cc] = ff == 0 ? QChar(QLatin1Char('.')) : QChar(QChar::fromLatin1('0' + ff));
		};
		set(r, c, f);
		if (m_mirror->isChecked() && c != 7 - c) set(r, 7 - c, f ? kMirrorPart[f] : 0);
		WriteMap();
	}

	void WriteMap()
	{
		m_grid->SetMap(m_lines);
		ApplyString("face_map", m_lines.join(QLatin1Char('\n')));
		if (!m_useMap->isChecked()) {
			m_loading = true;
			m_useMap->setChecked(true);
			m_loading = false;
			ApplyInt("face_mode", 1);
		}
	}

	void LoadFromSource()
	{
		m_eyeColor   = QColor(0x18, 0x18, 0x18);
		m_blinkColor = QColor(0x18, 0x18, 0x18);
		m_mouthColor = QColor(0x10, 0x10, 0x28);
		QString map = DefaultFaceMap();
		QString skinPath;
		bool useMap = false, guides = false;
		if (!m_currentSource.isEmpty()) {
			obs_source_t *src = obs_get_source_by_name(m_currentSource.toUtf8().constData());
			if (src) {
				obs_data_t *s = obs_source_get_settings(src);
				if (s) {
					uint32_t ec = (uint32_t)obs_data_get_int(s, "eye_color");
					uint32_t bc = (uint32_t)obs_data_get_int(s, "blink_color");
					uint32_t mc = (uint32_t)obs_data_get_int(s, "mouth_color");
					m_eyeColor   = QColor(ec & 0xFF, (ec >> 8) & 0xFF, (ec >> 16) & 0xFF);
					m_blinkColor = QColor(bc & 0xFF, (bc >> 8) & 0xFF, (bc >> 16) & 0xFF);
					m_mouthColor = QColor(mc & 0xFF, (mc >> 8) & 0xFF, (mc >> 16) & 0xFF);
					const char *fm = obs_data_get_string(s, "face_map");
					if (fm && *fm) map = QString::fromUtf8(fm);
					const char *sp = obs_data_get_string(s, "skin_path");
					if (sp) skinPath = QString::fromUtf8(sp);
					useMap = obs_data_get_int(s, "face_mode") == 1;
					guides = obs_data_get_bool(s, "guides");
					m_loading = true;
					m_poseCombo->setCurrentIndex((int)obs_data_get_int(s, "pose"));
					m_exprCombo->setCurrentIndex((int)obs_data_get_int(s, "expression"));
					m_fxCombo->setCurrentIndex((int)obs_data_get_int(s, "fx_type"));
					m_loading = false;
					obs_data_release(s);
				}
				obs_source_release(src);
			}
		}
		m_loading = true;
		m_useMap->setChecked(useMap);
		m_guides->setChecked(guides);
		m_loading = false;

		m_lines = NormaliseMap(map);
		m_grid->SetMap(m_lines);

		QImage face;
		QImage skin(skinPath);
		if (!skin.isNull() && skin.width() >= 64) {
			face = QImage(8, 8, QImage::Format_ARGB32);
			float k = skin.width() / 64.f;
			for (int r = 0; r < 8; ++r)
				for (int c = 0; c < 8; ++c)
					face.setPixelColor(c, r, skin.pixelColor((int)((8.5f + c) * k), (int)((8.5f + r) * k)));
		}
		m_grid->SetFace(face);
		UpdateColorButtons();
	}

	void ApplyInt(const char *key, int value)
	{
		if (m_currentSource.isEmpty() || m_loading) return;
		obs_source_t *src = obs_get_source_by_name(m_currentSource.toUtf8().constData());
		if (!src) return;
		obs_data_t *s = obs_source_get_settings(src);
		if (s) { obs_data_set_int(s, key, (long long)value); obs_source_update(src, s); obs_data_release(s); }
		obs_source_release(src);
	}

	void ApplyBool(const char *key, bool value)
	{
		if (m_currentSource.isEmpty() || m_loading) return;
		obs_source_t *src = obs_get_source_by_name(m_currentSource.toUtf8().constData());
		if (!src) return;
		obs_data_t *s = obs_source_get_settings(src);
		if (s) { obs_data_set_bool(s, key, value); obs_source_update(src, s); obs_data_release(s); }
		obs_source_release(src);
	}

	void ApplyString(const char *key, const QString &value)
	{
		if (m_currentSource.isEmpty() || m_loading) return;
		obs_source_t *src = obs_get_source_by_name(m_currentSource.toUtf8().constData());
		if (!src) return;
		obs_data_t *s = obs_source_get_settings(src);
		if (s) {
			obs_data_set_string(s, key, value.toUtf8().constData());
			obs_source_update(src, s);
			obs_data_release(s);
		}
		obs_source_release(src);
	}

	void UpdateColorButtons()
	{
		auto style = [](QPushButton *b, const QColor &col) {
			QString fg = (col.lightness() > 128) ? QStringLiteral("#000") : QStringLiteral("#fff");
			b->setStyleSheet(QStringLiteral(
				"QPushButton { background:%1; color:%2; border:1px solid #555; }")
				.arg(col.name(), fg));
		};
		style(m_eyeColorBtn, m_eyeColor);
		style(m_blinkColorBtn, m_blinkColor);
		style(m_mouthColorBtn, m_mouthColor);
	}

	void PickColour(QColor &target, const char *key)
	{
		QColor c = QColorDialog::getColor(target, this, tr("Choose color"));
		if (!c.isValid()) return;
		target = c;
		ApplyInt(key, (int)PackColour(c));
		UpdateColorButtons();
	}
};

/* ===========================================================================
 *  Cursor tracking (runs on the Qt UI thread; the render thread only reads the result)
 * =========================================================================== */
static QTimer *g_cursor_timer = nullptr;

static void start_cursor_tracker()
{
	QCoreApplication *app = QCoreApplication::instance();
	if (!app || g_cursor_timer) return;
	g_cursor_timer = new QTimer(app);
	g_cursor_timer->setInterval(16);
	QObject::connect(g_cursor_timer, &QTimer::timeout, []() {
		const QPoint pos = QCursor::pos();
		QRect g;
		const int mode = g_cursor_mode.load();
		QScreen *primary = QGuiApplication::primaryScreen();
		if (mode == 1) {
			if (primary) g = primary->virtualGeometry();
		} else if (mode == 2) {
			if (primary) g = primary->geometry();
		} else {
			QScreen *scr = QGuiApplication::screenAt(pos);
			if (!scr) scr = primary;
			if (scr) g = scr->geometry();
		}
		if (g.width() <= 0 || g.height() <= 0) return;
		const float cx = (float)g.x() + (float)g.width() * 0.5f;
		const float cy = (float)g.y() + (float)g.height() * 0.5f;
		const float nx = ((float)pos.x() - cx) / ((float)g.width() * 0.5f);
		const float ny = ((float)pos.y() - cy) / ((float)g.height() * 0.5f);
		g_cursor_x.store(std::clamp(nx, -1.f, 1.f));
		g_cursor_y.store(std::clamp(ny, -1.f, 1.f));
	});
	g_cursor_timer->start();
}

/* ===========================================================================
 *  Minecraft account sync. Network work runs on a short-lived worker thread so
 *  OBS never freezes; results are applied back on the Qt UI thread.
 * =========================================================================== */
struct McState {
	qint64 last = 0;
	bool busy = false;
	QString user;
	QString uuid;
	QString skin_url;
	QString cape_url;
	qint64 backoff_until = 0;
	QString last_error;
};

struct McResult {
	bool ok = false;
	bool rate_limited = false;
	bool changed = false;
	bool slim = false;
	QString error;
	QString uuid;
	QString skin_url;
	QString cape_url;
	QString skin_file;
	QString cape_file;
};

static size_t mc_curl_write(void *p, size_t s, size_t n, void *u)
{
	static_cast<std::string *>(u)->append(static_cast<char *>(p), s * n);
	return s * n;
}

static bool mc_http_get(const QString &url, QByteArray &out, QString &err, long *code_out = nullptr, long timeout = 15)
{
	CURL *c = curl_easy_init();
	if (!c) {
		err = QStringLiteral("curl init failed");
		return false;
	}
	std::string body;
	const QByteArray url_bytes = url.toUtf8();
	curl_easy_setopt(c, CURLOPT_URL, url_bytes.constData());
	curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, mc_curl_write);
	curl_easy_setopt(c, CURLOPT_WRITEDATA, &body);
	curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
	curl_easy_setopt(c, CURLOPT_USERAGENT, "skin-avatar-obs-plugin");
	curl_easy_setopt(c, CURLOPT_TIMEOUT, timeout);
	curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);

	const CURLcode r = curl_easy_perform(c);
	long code = 0;
	if (r == CURLE_OK) curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
	curl_easy_cleanup(c);
	if (code_out) *code_out = code;

	if (r != CURLE_OK) {
		err = QString::fromUtf8(curl_easy_strerror(r));
		return false;
	}
	if (code < 200 || code >= 300) {
		err = QStringLiteral("HTTP %1").arg(code);
		return false;
	}
	out = QByteArray(body.data(), (int)body.size());
	return true;
}

static QString mc_to_https(QString u)
{
	if (u.startsWith(QStringLiteral("http://"))) u.replace(0, 4, QStringLiteral("https"));
	return u;
}

static QString mc_save_texture(const QString &url, const QByteArray &png)
{
	const QString dir = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation) +
						QStringLiteral("/skin_avatar");
	QDir().mkpath(dir);
	const QString file = dir + QLatin1Char('/') +
						 QString::fromLatin1(QCryptographicHash::hash(url.toUtf8(), QCryptographicHash::Sha1).toHex()) +
						 QStringLiteral(".png");
	QFile f(file);
	if (!f.open(QIODevice::WriteOnly)) return QString();
	f.write(png);
	f.close();
	return file;
}

static McResult mc_fetch(const QString &user, QString uuid, const QString &old_skin, const QString &old_cape)
{
	McResult r;
	QString err;
	QByteArray body;

	if (uuid.isEmpty()) {
		QString clean = user;
		clean.remove(QLatin1Char('-'));
		const QRegularExpression hex(QStringLiteral("^[0-9a-fA-F]{32}$"));
		if (hex.match(clean).hasMatch()) {
			uuid = clean.toLower();
		} else {
			long code = 0;
			const QString url = QStringLiteral("https://api.mojang.com/users/profiles/minecraft/") +
								QString::fromUtf8(QUrl::toPercentEncoding(user));
			if (!mc_http_get(url, body, err, &code)) {
				r.error = (code == 404 || code == 204) ? QStringLiteral("username not found") : err;
				r.rate_limited = code == 429;
				return r;
			}
			uuid = QJsonDocument::fromJson(body).object().value(QStringLiteral("id")).toString();
			if (uuid.isEmpty()) {
				r.error = QStringLiteral("username not found");
				return r;
			}
		}
	}
	r.uuid = uuid;

	long profile_code = 0;
	if (!mc_http_get(QStringLiteral("https://sessionserver.mojang.com/session/minecraft/profile/") + uuid +
						 QStringLiteral("?unsigned=true"),
					 body, err, &profile_code)) {
		r.error = err;
		r.rate_limited = profile_code == 429;
		return r;
	}
	const QJsonArray props = QJsonDocument::fromJson(body).object().value(QStringLiteral("properties")).toArray();
	QByteArray raw;
	for (const QJsonValue &v : props) {
		const QJsonObject p = v.toObject();
		if (p.value(QStringLiteral("name")).toString() == QStringLiteral("textures"))
			raw = QByteArray::fromBase64(p.value(QStringLiteral("value")).toString().toUtf8());
	}
	const QJsonObject tex = QJsonDocument::fromJson(raw).object().value(QStringLiteral("textures")).toObject();
	const QJsonObject skin = tex.value(QStringLiteral("SKIN")).toObject();
	const QString skin_url = skin.value(QStringLiteral("url")).toString();
	const QString cape_url = tex.value(QStringLiteral("CAPE")).toObject().value(QStringLiteral("url")).toString();
	if (skin_url.isEmpty()) {
		r.error = QStringLiteral("this account has no custom skin");
		return r;
	}
	r.skin_url = skin_url;
	r.cape_url = cape_url;
	r.slim = skin.value(QStringLiteral("metadata")).toObject().value(QStringLiteral("model")).toString() ==
			 QStringLiteral("slim");

	if (skin_url == old_skin && cape_url == old_cape) {
		r.ok = true;
		return r;
	}

	QByteArray png;
	if (!mc_http_get(mc_to_https(skin_url), png, err)) {
		r.error = err;
		return r;
	}
	QImage img;
	if (!img.loadFromData(png)) {
		r.error = QStringLiteral("skin download was not a valid image");
		return r;
	}
	r.skin_file = mc_save_texture(skin_url, png);
	if (r.skin_file.isEmpty()) {
		r.error = QStringLiteral("could not write the skin file");
		return r;
	}

	if (!cape_url.isEmpty()) {
		QByteArray cape;
		QImage c;
		if (mc_http_get(mc_to_https(cape_url), cape, err) && c.loadFromData(cape))
			r.cape_file = mc_save_texture(cape_url, cape);
	}

	r.ok = true;
	r.changed = true;
	return r;
}

class McSync {
public:
	McSync() : m_alive(std::make_shared<bool>(true))
	{
		m_timer.setInterval(1000);
		QObject::connect(&m_timer, &QTimer::timeout, [this]() { Tick(); });
		m_timer.start();
	}

	~McSync()
	{
		m_timer.stop();
		*m_alive = false;
	}

private:
	QTimer m_timer;
	QHash<QString, McState> m_state;
	std::shared_ptr<bool> m_alive;

	void Tick()
	{
		struct Ctx { QStringList names; } ctx;
		obs_enum_sources([](void *p, obs_source_t *s) -> bool {
			auto *c = static_cast<Ctx *>(p);
			const char *id = obs_source_get_id(s);
			if (id && std::strcmp(id, kSourceId) == 0) {
				const char *n = obs_source_get_name(s);
				if (n && *n) c->names.append(QString::fromUtf8(n));
			}
			return true;
		}, &ctx);

		const bool force = g_mc_force.exchange(false);
		const qint64 now = QDateTime::currentSecsSinceEpoch();
		for (const QString &n : ctx.names) {
			McState &st = m_state[n];
			if (st.busy) continue;
			if (!force && now < st.backoff_until) continue;
			obs_source_t *src = obs_get_source_by_name(n.toUtf8().constData());
			if (!src) continue;
			obs_data_t *s = obs_source_get_settings(src);
			const bool on = obs_data_get_bool(s, "mc_sync");
			const QString user = QString::fromUtf8(obs_data_get_string(s, "mc_username")).trimmed();
			const double secs = obs_data_get_int(s, "mc_refresh_sec");
			obs_data_release(s);
			obs_source_release(src);
			if (!on || user.isEmpty()) continue;

			const bool changed = user != st.user;
			const bool due = now - st.last >= (qint64)std::max(5.0, secs);
			if (!force && !changed && !due) continue;
			if (changed) {
				st.user = user;
				st.uuid.clear();
				st.skin_url.clear();
				st.cape_url.clear();
			}
			st.busy = true;
			st.last = now;

			const QString uuid = st.uuid, old_skin = st.skin_url, old_cape = st.cape_url;
			std::shared_ptr<bool> alive = m_alive;
			std::thread([this, alive, n, user, uuid, old_skin, old_cape]() {
				const McResult r = mc_fetch(user, uuid, old_skin, old_cape);
				QMetaObject::invokeMethod(QCoreApplication::instance(), [this, alive, n, user, r]() {
					if (!*alive) return;
					Done(n, user, r);
				}, Qt::QueuedConnection);
			}).detach();
		}
	}

	void Done(const QString &name, const QString &user, const McResult &r)
	{
		McState &st = m_state[name];
		st.busy = false;
		if (st.user != user) return;
		if (!r.ok) {
			if (r.rate_limited) st.backoff_until = QDateTime::currentSecsSinceEpoch() + 60;
			if (r.error != st.last_error) {
				obs_log(LOG_WARNING, "skin avatar: Minecraft sync for '%s' failed: %s%s", name.toUtf8().constData(),
						r.error.toUtf8().constData(), r.rate_limited ? " (backing off for 60s)" : "");
				st.last_error = r.error;
			}
			return;
		}
		st.last_error.clear();
		st.uuid = r.uuid;
		if (!r.changed) return;
		st.skin_url = r.skin_url;
		st.cape_url = r.cape_url;

		obs_source_t *src = obs_get_source_by_name(name.toUtf8().constData());
		if (!src) return;
		obs_data_t *s = obs_source_get_settings(src);
		obs_data_set_string(s, "skin_path", r.skin_file.toUtf8().constData());
		obs_data_set_int(s, "arm_mode", r.slim ? 2 : 1);
		if (obs_data_get_bool(s, "mc_cape")) obs_data_set_string(s, "cape_path", r.cape_file.toUtf8().constData());
		obs_source_update(src, s);
		obs_data_release(s);
		obs_source_release(src);
		obs_log(LOG_INFO, "skin avatar: updated skin for '%s' from Minecraft account", name.toUtf8().constData());
	}
};

static McSync *g_mc = nullptr;

/* ===========================================================================
 *  Minecraft texture download: gets the official client from Mojang once, then
 *  unpacks only the textures this plugin uses into a local cache folder.
 * =========================================================================== */
static quint16 zip_u16(const uchar *p) { return (quint16)(p[0] | (p[1] << 8)); }
static quint32 zip_u32(const uchar *p)
{
	return (quint32)p[0] | ((quint32)p[1] << 8) | ((quint32)p[2] << 16) | ((quint32)p[3] << 24);
}

static bool zip_extract_textures(const QByteArray &zip, const QString &out_dir, int &count, QString &err)
{
	static const char *const kTextureRoot = "assets/minecraft/textures/";
	static const char *const kModelRoot = "assets/minecraft/models/";
	static const char *const kItemsRoot = "assets/minecraft/items/";
	count = 0;
	const uchar *d = reinterpret_cast<const uchar *>(zip.constData());
	const qint64 n = zip.size();
	if (n < 22) {
		err = QStringLiteral("not a zip file");
		return false;
	}
	qint64 eocd = -1;
	const qint64 lowest = std::max<qint64>(0, n - 22 - 65535);
	for (qint64 i = n - 22; i >= lowest; --i) {
		if (zip_u32(d + i) == 0x06054b50u) {
			eocd = i;
			break;
		}
	}
	if (eocd < 0) {
		err = QStringLiteral("zip directory not found");
		return false;
	}
	const quint16 entries = zip_u16(d + eocd + 10);
	const quint32 cd_off = zip_u32(d + eocd + 16);
	if (entries == 0xFFFF || cd_off == 0xFFFFFFFFu) {
		err = QStringLiteral("zip64 archives are not supported");
		return false;
	}

	qint64 p = cd_off;
	for (quint16 e = 0; e < entries; ++e) {
		if (p + 46 > n || zip_u32(d + p) != 0x02014b50u) {
			err = QStringLiteral("bad zip directory entry");
			return false;
		}
		const quint16 method = zip_u16(d + p + 10);
		const quint32 csize = zip_u32(d + p + 20);
		const quint32 usize = zip_u32(d + p + 24);
		const quint16 nlen = zip_u16(d + p + 28);
		const quint16 elen = zip_u16(d + p + 30);
		const quint16 clen = zip_u16(d + p + 32);
		const quint32 lho = zip_u32(d + p + 42);
		if (p + 46 + nlen > n) {
			err = QStringLiteral("bad zip directory entry");
			return false;
		}
		const QString name = QString::fromUtf8(reinterpret_cast<const char *>(d + p + 46), nlen);
		p += 46 + nlen + elen + clen;

		if (name.contains(QLatin1String(".."))) continue;
		QString rel;
		bool wanted = false;
		if (name.startsWith(QLatin1String(kTextureRoot)) && name.endsWith(QLatin1String(".png"))) {
			// Item and block models can reference textures outside the old
			// hand-picked folders (mob heads, decorated pots, special items, etc.).
			// Keep every vanilla PNG so every downloaded model can resolve its texture.
			rel = name.mid((int)std::strlen(kTextureRoot));
			wanted = true;
		} else if (name.startsWith(QLatin1String(kModelRoot)) && name.endsWith(QLatin1String(".json"))) {
			rel = QStringLiteral("models/") + name.mid((int)std::strlen(kModelRoot)); wanted = true;
		} else if (name.startsWith(QLatin1String(kItemsRoot)) && name.endsWith(QLatin1String(".json"))) {
			rel = QStringLiteral("items/") + name.mid((int)std::strlen(kItemsRoot)); wanted = true;
		}
		if (!wanted) continue;

		if ((qint64)lho + 30 > n || zip_u32(d + lho) != 0x04034b50u) continue;
		const qint64 data_off = (qint64)lho + 30 + zip_u16(d + lho + 26) + zip_u16(d + lho + 28);
		if (data_off + csize > n) continue;

		QByteArray out;
		if (method == 0) {
			out = QByteArray(reinterpret_cast<const char *>(d + data_off), (int)csize);
		} else if (method == 8) {
			out.resize((int)usize);
			z_stream zs;
			std::memset(&zs, 0, sizeof(zs));
			if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) continue;
			zs.next_in = const_cast<Bytef *>(d + data_off);
			zs.avail_in = csize;
			zs.next_out = reinterpret_cast<Bytef *>(out.data());
			zs.avail_out = usize;
			const int rc = inflate(&zs, Z_FINISH);
			inflateEnd(&zs);
			if (rc != Z_STREAM_END) continue;
		} else {
			continue;
		}

		const QString dest = out_dir + QLatin1Char('/') + rel;
		QDir().mkpath(QFileInfo(dest).absolutePath());
		QFile f(dest);
		if (!f.open(QIODevice::WriteOnly)) continue;
		f.write(out);
		f.close();
		++count;
	}
	return true;
}

struct AssetResult {
	bool ok = false;
	QString error;
	QString root;
	QString version;
};

static AssetResult assets_prepare(const QString &want)
{
	AssetResult r;
	QString err;
	QByteArray body;
	const QString base = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation) +
						 QStringLiteral("/skin_avatar/mc_assets");
	QDir().mkpath(base);

	QString ver = want.trimmed();
	QJsonObject manifest;
	const bool have_manifest =
		mc_http_get(QStringLiteral("https://piston-meta.mojang.com/mc/game/version_manifest_v2.json"), body, err);
	if (have_manifest) manifest = QJsonDocument::fromJson(body).object();
	if (ver.isEmpty() && have_manifest)
		ver = manifest.value(QStringLiteral("latest")).toObject().value(QStringLiteral("release")).toString();

	if (ver.isEmpty()) {
		const QStringList cached = QDir(base).entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Time);
		for (const QString &c : cached) {
			if (QFile::exists(base + QLatin1Char('/') + c + QStringLiteral("/.done6"))) {
				ver = c;
				break;
			}
		}
	}
	if (ver.isEmpty()) {
		r.error = have_manifest ? QStringLiteral("could not work out a Minecraft version") : err;
		return r;
	}

	const QString dest = base + QLatin1Char('/') + ver;
	if (QFile::exists(dest + QStringLiteral("/.done6"))) {
		r.ok = true;
		r.root = dest;
		r.version = ver;
		return r;
	}
	if (!have_manifest) {
		r.error = err;
		return r;
	}

	QString ver_url;
	for (const QJsonValue &v : manifest.value(QStringLiteral("versions")).toArray()) {
		const QJsonObject o = v.toObject();
		if (o.value(QStringLiteral("id")).toString() == ver) ver_url = o.value(QStringLiteral("url")).toString();
	}
	if (ver_url.isEmpty()) {
		r.error = QStringLiteral("Minecraft version '%1' was not found").arg(ver);
		return r;
	}
	if (!mc_http_get(ver_url, body, err)) {
		r.error = err;
		return r;
	}
	const QJsonObject client =
		QJsonDocument::fromJson(body).object().value(QStringLiteral("downloads")).toObject().value(QStringLiteral("client")).toObject();
	const QString jar_url = client.value(QStringLiteral("url")).toString();
	const QString sha1 = client.value(QStringLiteral("sha1")).toString();
	if (jar_url.isEmpty()) {
		r.error = QStringLiteral("no client download listed for %1").arg(ver);
		return r;
	}

	QByteArray jar;
	if (!mc_http_get(jar_url, jar, err, nullptr, 900)) {
		r.error = err;
		return r;
	}
	if (!sha1.isEmpty() &&
		QString::fromLatin1(QCryptographicHash::hash(jar, QCryptographicHash::Sha1).toHex()) != sha1.toLower()) {
		r.error = QStringLiteral("downloaded client did not match its checksum");
		return r;
	}

	QDir(dest).removeRecursively();
	QDir().mkpath(dest);
	int count = 0;
	if (!zip_extract_textures(jar, dest, count, err)) {
		r.error = err;
		return r;
	}
	if (count == 0) {
		r.error = QStringLiteral("no textures were found in the client file");
		return r;
	}
	QFile done(dest + QStringLiteral("/.done6"));
	if (done.open(QIODevice::WriteOnly)) {
		done.write(QByteArray::number(count));
		done.close();
	}
	r.ok = true;
	r.root = dest;
	r.version = ver;
	return r;
}

class AssetSync {
public:
	AssetSync() : m_alive(std::make_shared<bool>(true))
	{
		m_timer.setInterval(3000);
		QObject::connect(&m_timer, &QTimer::timeout, [this]() { Tick(); });
		m_timer.start();
	}

	~AssetSync()
	{
		m_timer.stop();
		*m_alive = false;
	}

private:
	QTimer m_timer;
	std::shared_ptr<bool> m_alive;
	bool m_busy = false;
	qint64 m_retry_at = 0;
	QString m_done_key;

	static QStringList SourceNames()
	{
		struct Ctx { QStringList names; } ctx;
		obs_enum_sources([](void *p, obs_source_t *s) -> bool {
			auto *c = static_cast<Ctx *>(p);
			const char *id = obs_source_get_id(s);
			if (id && std::strcmp(id, kSourceId) == 0) {
				const char *n = obs_source_get_name(s);
				if (n && *n) c->names.append(QString::fromUtf8(n));
			}
			return true;
		}, &ctx);
		return ctx.names;
	}

	void Tick()
	{
		if (m_busy) return;
		const bool force = g_assets_force.exchange(false);
		bool any = false;
		QString want;
		for (const QString &n : SourceNames()) {
			obs_source_t *src = obs_get_source_by_name(n.toUtf8().constData());
			if (!src) continue;
			obs_data_t *s = obs_source_get_settings(src);
			if (obs_data_get_bool(s, "mc_assets_auto")) {
				if (!any) want = QString::fromUtf8(obs_data_get_string(s, "mc_assets_version")).trimmed();
				any = true;
			}
			obs_data_release(s);
			obs_source_release(src);
		}
		if (!any) return;

		const qint64 now = QDateTime::currentSecsSinceEpoch();
		if (!force && now < m_retry_at) return;
		if (!force && m_done_key == want && !assets_root_get().empty()) return;

		m_busy = true;
		std::shared_ptr<bool> alive = m_alive;
		std::thread([this, alive, want]() {
			const AssetResult r = assets_prepare(want);
			QMetaObject::invokeMethod(QCoreApplication::instance(), [this, alive, want, r]() {
				if (!*alive) return;
				Done(want, r);
			}, Qt::QueuedConnection);
		}).detach();
	}

	void Done(const QString &want, const AssetResult &r)
	{
		m_busy = false;
		if (!r.ok) {
			m_retry_at = QDateTime::currentSecsSinceEpoch() + 300;
			obs_log(LOG_WARNING, "skin avatar: texture download failed: %s", r.error.toUtf8().constData());
			return;
		}
		m_done_key = want;
		assets_root_set(r.root.toUtf8().constData());
		obs_log(LOG_INFO, "skin avatar: Minecraft %s textures ready", r.version.toUtf8().constData());
		for (const QString &n : SourceNames()) {
			obs_source_t *src = obs_get_source_by_name(n.toUtf8().constData());
			if (!src) continue;
			obs_data_t *s = obs_source_get_settings(src);
			obs_source_update(src, s);
			obs_data_release(s);
			obs_source_release(src);
		}
	}
};

static AssetSync *g_assets = nullptr;

class LinkReader {
public:
	LinkReader()
	{
		m_timer.setInterval(50);
		QObject::connect(&m_timer, &QTimer::timeout, [this]() { Poll(); });
		m_timer.start();
	}

	~LinkReader()
	{
		m_timer.stop();
		g_link_hurt.store(0.f);
	}

private:
	QTimer m_timer;
	int m_tick = 0;
	QStringList m_linked;
	QHash<QString, QString> m_applied;

	static int Material(const QString &item)
	{
		if (item.startsWith(QStringLiteral("chainmail_"))) return 1;
		if (item.startsWith(QStringLiteral("iron_"))) return 2;
		if (item.startsWith(QStringLiteral("golden_"))) return 3;
		if (item.startsWith(QStringLiteral("diamond_"))) return 4;
		if (item.startsWith(QStringLiteral("netherite_"))) return 5;
		return 0;
	}

	void RefreshLinked()
	{
		struct Ctx { QStringList names; } ctx;
		obs_enum_sources([](void *p, obs_source_t *s) -> bool {
			auto *c = static_cast<Ctx *>(p);
			const char *id = obs_source_get_id(s);
			if (id && std::strcmp(id, kSourceId) == 0) {
				const char *n = obs_source_get_name(s);
				if (n && *n) c->names.append(QString::fromUtf8(n));
			}
			return true;
		}, &ctx);

		QStringList linked;
		for (const QString &n : ctx.names) {
			obs_source_t *src = obs_get_source_by_name(n.toUtf8().constData());
			if (!src) continue;
			obs_data_t *s = obs_source_get_settings(src);
			if (obs_data_get_bool(s, "link_on")) linked.append(n);
			obs_data_release(s);
			obs_source_release(src);
		}
		m_linked = linked;
		for (auto it = m_applied.begin(); it != m_applied.end();) {
			if (!m_linked.contains(it.key())) it = m_applied.erase(it);
			else ++it;
		}
	}

	static QString CleanItem(const QString &raw)
	{
		QString out;
		for (const QChar ch : raw)
			if ((ch >= QLatin1Char('a') && ch <= QLatin1Char('z')) || (ch >= QLatin1Char('0') && ch <= QLatin1Char('9')) ||
				ch == QLatin1Char('_'))
				out.append(ch);
		return out;
	}

	void Apply(const QString &sig, const int mats[4], const QString &hand, const QString &off, const QString &foil)
	{
		for (const QString &n : m_linked) {
			if (m_applied.value(n) == sig) continue;
			m_applied[n] = sig;
			obs_source_t *src = obs_get_source_by_name(n.toUtf8().constData());
			if (!src) continue;
			obs_data_t *s = obs_source_get_settings(src);
			for (int i = 0; i < 4; ++i) obs_data_set_int(s, kArmorKeys[i], mats[i]);
			obs_data_set_string(s, "held_item", hand.toUtf8().constData());
			obs_data_set_string(s, "held_item_off", off.toUtf8().constData());
			for (int i = 0; i < 6; ++i) obs_data_set_bool(s, kFoilKeys[i], foil.size() > i && foil.at(i) == QLatin1Char('1'));
			obs_source_update(src, s);
			obs_data_release(s);
			obs_source_release(src);
		}
	}

	void Poll()
	{
		const float test = g_hurt_test.load();
		if (test > 0.f) g_hurt_test.store(std::max(0.f, test - 0.1f));

		if (m_tick++ % 20 == 0) RefreshLinked();
		if (m_linked.isEmpty()) {
			g_link_hurt.store(0.f);
			return;
		}

		QJsonObject o;
		bool active = false;
		QFile f(QDir::homePath() + QStringLiteral("/.skin-avatar-link/state.json"));
		if (f.open(QIODevice::ReadOnly)) {
			o = QJsonDocument::fromJson(f.readAll()).object();
			f.close();
			const qint64 now = QDateTime::currentMSecsSinceEpoch();
			const qint64 stamp = (qint64)o.value(QStringLiteral("time")).toDouble();
			active = o.value(QStringLiteral("in_game")).toBool() && now - stamp <= 5000;
		}

		if (!active) {
			g_link_hurt.store(0.f);
			const int none[4] = {0, 0, 0, 0};
			Apply(QStringLiteral("off"), none, QString(), QString(), QStringLiteral("000000"));
			return;
		}
		g_link_hurt.store((float)std::clamp(o.value(QStringLiteral("hurt")).toDouble(), 0.0, 1.0));

		const int mats[4] = {Material(o.value(QStringLiteral("helmet")).toString()),
							 Material(o.value(QStringLiteral("chest")).toString()),
							 Material(o.value(QStringLiteral("legs")).toString()),
							 Material(o.value(QStringLiteral("boots")).toString())};
		const QString hand = CleanItem(o.value(QStringLiteral("hand")).toString());
		const QString off = CleanItem(o.value(QStringLiteral("offhand")).toString());
		const QString foil = o.value(QStringLiteral("foil")).toString();
		const QString sig = QStringLiteral("%1,%2,%3,%4,%5,%6,%7").arg(mats[0]).arg(mats[1]).arg(mats[2]).arg(mats[3]).arg(hand, off, foil);
		Apply(sig, mats, hand, off, foil);
	}
};

static LinkReader *g_link = nullptr;

/* ===========================================================================
 *  Module entry
 * =========================================================================== */
bool obs_module_load(void)
{
	obs_log(LOG_INFO, "skin avatar: libcurl %s", curl_version());
	std::memset(&g_info, 0, sizeof(g_info));
	g_info.id = kSourceId;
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

	start_cursor_tracker();
	g_mc = new McSync();
	g_link = new LinkReader();
	g_assets = new AssetSync();

	auto *dock = new SkinAvatarDock();
	if (!obs_frontend_add_dock_by_id("skin_avatar_dock", "Skin Avatar", dock)) {
		obs_log(LOG_WARNING, "skin avatar: failed to register dock panel");
		delete dock;
	}

	obs_log(LOG_INFO, "skin avatar plugin loaded (version %s)", PLUGIN_VERSION);
	return true;
}

void obs_module_unload(void)
{
	delete g_assets;
	g_assets = nullptr;
	delete g_link;
	g_link = nullptr;
	delete g_mc;
	g_mc = nullptr;
	if (g_cursor_timer) {
		g_cursor_timer->stop();
		g_cursor_timer = nullptr;
	}
	obs_frontend_remove_dock("skin_avatar_dock");
}

#include "plugin-main.moc"
