#include <obs-module.h>
#include <obs-frontend-api.h>
#include <graphics/graphics.h>
#include <graphics/image-file.h>
#include <graphics/vec2.h>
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
#include <cctype>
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
	bool tinted = false;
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
	std::string flatLayer;
	bool handheld = false;
};

struct Particle {
	float x, y, z, vx, vy, vz, life, maxlife, seed, size, rot, spin;
	int ci;
};

const int kEyeTypeCount = 7;
const int kPoseCount = 15;
const int kExprCount = 10;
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
// The same shader draws the avatar, the shadow and the enchant glint.
const char *kTintEffect = R"(
uniform float4x4 ViewProj;
uniform texture2d image;
uniform texture2d glint_tex;
uniform float4 tint = {1.0, 1.0, 1.0, 1.0};
uniform float4 flash = {0.0, 0.0, 0.0, 0.0};
uniform float glint_amount = 0.0;
uniform float glint_time = 0.0;
uniform float glint_has = 0.0;
uniform float glint_scale = 8.0;
uniform float glint_strength = 0.75;
uniform float2 glint_off = {0.0, 0.0};

sampler_state def_sampler {
	Filter   = Point;
	AddressU = Clamp;
	AddressV = Clamp;
};

sampler_state glint_sampler {
	Filter   = Point;
	AddressU = Wrap;
	AddressV = Wrap;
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

	clip(c.a - 0.01);

	float3 rgb = c.rgb * tint.rgb + flash.rgb;
	if (glint_amount > 0.0) {
		if (glint_has > 0.5) {
			float2 p = vert_in.uv * glint_scale;
			float2 q = float2(0.98480775 * p.x - 0.17364818 * p.y, 0.17364818 * p.x + 0.98480775 * p.y) + glint_off;
			float3 gl = glint_tex.Sample(glint_sampler, q).rgb * glint_strength;
			rgb += gl * gl;
		} else {
			float2 g = vert_in.uv * 8.0;
			float b1 = 0.5 + 0.5 * sin((g.x + g.y * 0.5) * 6.2831853 + glint_time * 2.2);
			float b2 = 0.5 + 0.5 * sin((g.y - g.x * 0.4) * 5.0 - glint_time * 1.5);
			float k = smoothstep(0.35, 1.0, b1 * b2 + 0.1 * b1);
			rgb += float3(0.55, 0.28, 1.0) * k * 0.6;
		}
	}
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

	std::atomic<float> f1c{500.f};
	std::atomic<float> f2c{1500.f};
	std::atomic<float> hiss{0.f};
	std::vector<float> fft_ring;
	int fft_pos = 0;
	int fft_fill = 0;
	float f1_s = 500.f, f2_s = 1500.f, hiss_s = 0.f;
	float f1_lo = 300.f, f1_hi = 800.f, f2_lo = 900.f, f2_hi = 2400.f;
	int vis = 0;
	float vis_hold = 0.f;
	float vis_log = 0.f;
	bool visemes = true;
	bool vis_debug = false;
	float vis_f1 = 0.5f;
	float vis_front = 0.6f;
	float vis_back = 0.4f;
	float vis_hiss = 0.35f;
	float vis_soft = 0.4f;
	float vis_hold_ms = 70.f;
	bool auto_range = true;
	float peak_db = -60.f;

	bool invisible = false;
	bool potion_on = true;
	float potion_density = 1.f;
	bool potion_faint = false;
	std::vector<uint32_t> potion_colors;
	float potion_rgb[3] = {1.f, 1.f, 1.f};
	int potion_n = 0;
	float potion_emit = 0.f;
	std::vector<Particle> potion_p;
	std::vector<gs_texture_t *> potion_tex;

	gs_texture_t *shadow_tex = nullptr;
	gs_texture_t *glint_item = nullptr;
	gs_texture_t *glint_entity = nullptr;
	std::string glint_dir;
	float glint_strength = 0.75f;
	float glint_speed = 0.5f;
	bool shadow_on = true;
	float shadow_strength = 0.6f;
	float shadow_size = 1.f;

	float body_follow = 0.35f;
	float squash_amount = 1.f;
	Spring by, bl, sq;
	float prev_yb = 0.f;

	bool idle_on = true;
	float idle_delay = 8.f;
	float silent = 0.f;
	float idle_next = 0.f;
	float idle_left = 0.f;
	int idle_pose = -1;
	int eff_pose = 0;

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
static void fft_inplace(float *re, float *im, int n)
{
	for (int i = 1, j = 0; i < n; ++i) {
		int bit = n >> 1;
		for (; j & bit; bit >>= 1) j ^= bit;
		j ^= bit;
		if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
	}
	for (int len = 2; len <= n; len <<= 1) {
		const float ang = -2.f * kPi / (float)len;
		const float wr = std::cos(ang), wi = std::sin(ang);
		for (int i = 0; i < n; i += len) {
			float cr = 1.f, ci = 0.f;
			for (int k = 0; k < len / 2; ++k) {
				const int u = i + k, v = i + k + len / 2;
				const float tr = re[v] * cr - im[v] * ci;
				const float ti = re[v] * ci + im[v] * cr;
				re[v] = re[u] - tr;
				im[v] = im[u] - ti;
				re[u] += tr;
				im[u] += ti;
				const float ncr = cr * wr - ci * wi;
				ci = cr * wi + ci * wr;
				cr = ncr;
			}
		}
	}
}

// Rough vowel features from a 1024-sample window: the energy centroid of the
// F1 band (250-1000 Hz) and F2 band (1000-3200 Hz), plus how much of the
// energy is high-frequency hiss (4-10 kHz) for s / sh / f sounds.
static void analyze_voice(Avatar *a, float rate)
{
	const int N = 1024;
	static const std::vector<float> win = []() {
		std::vector<float> w(N);
		for (int i = 0; i < N; ++i) w[i] = 0.5f - 0.5f * std::cos(2.f * kPi * (float)i / (float)(N - 1));
		return w;
	}();
	float re[N], im[N];
	for (int i = 0; i < N; ++i) {
		re[i] = a->fft_ring[(size_t)((a->fft_pos + i) & (N - 1))] * win[i];
		im[i] = 0.f;
	}
	fft_inplace(re, im, N);
	const float bin_hz = rate / (float)N;
	double e1 = 0.0, w1 = 0.0, e2 = 0.0, w2 = 0.0, eh = 0.0, et = 0.0;
	for (int k = 1; k < N / 2; ++k) {
		const float f = (float)k * bin_hz;
		const double p = (double)re[k] * re[k] + (double)im[k] * im[k];
		if (f >= 250.f && f < 1000.f) { e1 += p; w1 += p * f; }
		else if (f >= 1000.f && f < 3200.f) { e2 += p; w2 += p * f; }
		if (f >= 250.f && f < 10000.f) et += p;
		if (f >= 4000.f && f < 10000.f) eh += p;
	}
	if (et < 0.05 || e1 <= 0.0 || e2 <= 0.0) return;
	a->f1c.store((float)(w1 / e1));
	a->f2c.store((float)(w2 / e2));
	a->hiss.store((float)(eh / et));
}

void audio_cb(void *param, obs_source_t *, const struct audio_data *audio, bool muted)
{
	Avatar *a = static_cast<Avatar *>(param);
	float level = 0.f;
	if (!muted && audio->frames && audio->data[0]) {
		const float *d = reinterpret_cast<const float *>(audio->data[0]);
		double sum = 0.0;
		for (uint32_t i = 0; i < audio->frames; i++) sum += (double)d[i] * d[i];
		level = (float)std::sqrt(sum / audio->frames);

		if (a->fft_ring.size() != 1024) {
			a->fft_ring.assign(1024, 0.f);
			a->fft_pos = 0;
			a->fft_fill = 0;
		}
		struct obs_audio_info oai;
		float rate = 48000.f;
		if (obs_get_audio_info(&oai)) rate = (float)oai.samples_per_sec;
		for (uint32_t i = 0; i < audio->frames; i++) {
			a->fft_ring[(size_t)a->fft_pos] = d[i];
			a->fft_pos = (a->fft_pos + 1) & 1023;
			if (++a->fft_fill >= 512) {
				a->fft_fill = 0;
				if (level > 0.003f) analyze_voice(a, rate);
			}
		}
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

void load_glints(Avatar *a)
{
	if (a->glint_item) { gs_texture_destroy(a->glint_item); a->glint_item = nullptr; }
	if (a->glint_entity) { gs_texture_destroy(a->glint_entity); a->glint_entity = nullptr; }
	if (a->item_dir.empty()) return;
	std::string base = a->item_dir;
	if (base.back() != '/' && base.back() != '\\') base += '/';
	const std::string dirs[2] = {base + "misc/", base + "textures/misc/"};
	for (const std::string &d : dirs) {
		if (!a->glint_item) a->glint_item = gs_texture_create_from_file((d + "enchanted_glint_item.png").c_str());
		if (!a->glint_entity) a->glint_entity = gs_texture_create_from_file((d + "enchanted_glint_entity.png").c_str());
	}
}

gs_texture_t *make_shadow_texture()
{
	const int N = 64;
	std::vector<uint8_t> px((size_t)N * N * 4, 255);
	for (int y = 0; y < N; ++y) {
		for (int x = 0; x < N; ++x) {
			const float dx = ((float)x + 0.5f) / N * 2.f - 1.f;
			const float dy = ((float)y + 0.5f) / N * 2.f - 1.f;
			float v = std::clamp(1.f - std::sqrt(dx * dx + dy * dy), 0.f, 1.f);
			v = v * v * (3.f - 2.f * v);
			px[((size_t)y * N + x) * 4 + 3] = (uint8_t)(v * 255.f);
		}
	}
	const uint8_t *data = px.data();
	return gs_texture_create(N, N, GS_RGBA, 1, &data, 0);
}

void textured_floor(float hx, float hz, float y)
{
	gs_render_start(true);
	gs_texcoord(0.f, 0.f, 0); gs_vertex3f(-hx, y, -hz);
	gs_texcoord(1.f, 0.f, 0); gs_vertex3f(hx, y, -hz);
	gs_texcoord(1.f, 1.f, 0); gs_vertex3f(hx, y, hz);
	gs_texcoord(0.f, 0.f, 0); gs_vertex3f(-hx, y, -hz);
	gs_texcoord(1.f, 1.f, 0); gs_vertex3f(hx, y, hz);
	gs_texcoord(0.f, 1.f, 0); gs_vertex3f(-hx, y, hz);
	gs_vertbuffer_t *vb = gs_render_save();
	if (vb) {
		gs_load_vertexbuffer(vb);
		gs_draw(GS_TRIS, 0, 0);
		gs_vertexbuffer_destroy(vb);
	}
}

struct PotionDef { const char *id; uint32_t rgb; };
const PotionDef kPotionDefs[] = {
	{"speed", 0x33EBFF}, {"slowness", 0x8BAFE0}, {"haste", 0xD9C043}, {"mining_fatigue", 0x4A4217},
	{"strength", 0xFFC700}, {"instant_health", 0xF82423}, {"instant_damage", 0x430A09},
	{"jump_boost", 0xFDFF84}, {"nausea", 0x551D4A}, {"regeneration", 0xCD5CAB},
	{"resistance", 0x99453A}, {"fire_resistance", 0xE49A3A}, {"water_breathing", 0x98DAC0},
	{"invisibility", 0xF6F6F6}, {"blindness", 0x1F1F23}, {"night_vision", 0xC2FF66},
	{"hunger", 0x587653}, {"weakness", 0x484D48}, {"poison", 0x87A363}, {"wither", 0x352A27},
	{"health_boost", 0xF87D23}, {"absorption", 0x2552A5}, {"saturation", 0xF82423},
	{"glowing", 0x94A061}, {"levitation", 0xCEFFFF}, {"luck", 0x59C106}, {"bad_luck", 0xC0A44D},
	{"slow_falling", 0xF3CFB9}, {"conduit_power", 0x1DC2D1}, {"dolphins_grace", 0x88A3BE},
	{"bad_omen", 0x0B6138}, {"hero_of_the_village", 0x44FF44}, {"darkness", 0x292721},
	{"trial_omen", 0x16A6A6}, {"raid_omen", 0xDE4058}, {"wind_charged", 0xBDC9FF},
	{"weaving", 0x78695A}, {"oozing", 0x99FFA3}, {"infested", 0x8C9B8C}
};
const int kPotionDefCount = (int)(sizeof(kPotionDefs) / sizeof(kPotionDefs[0]));

// Accepts effect names (speed, minecraft:regeneration) and #RRGGBB, separated by commas or spaces.
void parse_potion_colors(const std::string &list, std::vector<uint32_t> &out)
{
	out.clear();
	std::string tok;
	auto flush = [&]() {
		if (tok.empty()) return;
		std::string t = tok;
		tok.clear();
		if (t[0] == '#') {
			char *e = nullptr;
			const unsigned long v = std::strtoul(t.c_str() + 1, &e, 16);
			if (e != t.c_str() + 1) out.push_back((uint32_t)(v & 0xFFFFFF));
			return;
		}
		const size_t c = t.find_last_of(":.");
		if (c != std::string::npos) t = t.substr(c + 1);
		for (int i = 0; i < kPotionDefCount; ++i)
			if (t == kPotionDefs[i].id) { out.push_back(kPotionDefs[i].rgb); return; }
	};
	for (char ch : list) {
		if (ch == ',' || ch == ' ' || ch == ';' || ch == '\n' || ch == '\t') flush();
		else tok += (char)std::tolower((unsigned char)ch);
	}
	flush();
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
	for (gs_texture_t *tex : a->potion_tex)
		if (tex) gs_texture_destroy(tex);
	a->potion_tex.clear();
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

gs_texture_t *make_potion_fallback(int frame)
{
	std::vector<uint8_t> px((size_t)8 * 8 * 4, 0);
	const float r = 3.6f - 0.4f * (float)frame;
	for (int y = 0; y < 8; ++y) {
		for (int x = 0; x < 8; ++x) {
			const float dx = (float)x + 0.5f - 4.f, dy = (float)y + 0.5f - 4.f;
			const float d = std::sqrt(dx * dx + dy * dy);
			if (d > std::max(r, 0.8f)) continue;
			const float k = d > r - 1.f ? 0.75f : 1.f;
			uint8_t *o = &px[((size_t)y * 8 + x) * 4];
			o[0] = o[1] = o[2] = (uint8_t)(255.f * k);
			o[3] = 255;
		}
	}
	const uint8_t *data = px.data();
	return gs_texture_create(8, 8, GS_RGBA, 1, &data, 0);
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
	// Potion swirl frames (large to small over a particle's life): effect_0..7, or spell_0..7 on older versions.
	auto load_potion = [&](const char *prefix) {
		for (int i = 0; i < 8 && !directory.empty(); ++i) {
			std::string path = directory;
			if (path.back() != '/' && path.back() != '\\') path += '/';
			path += std::string(prefix) + std::to_string(i) + ".png";
			gs_texture_t *tex = gs_texture_create_from_file(path.c_str());
			if (!tex) break;
			a->potion_tex.push_back(tex);
		}
		if (a->potion_tex.size() != 8) {
			for (gs_texture_t *tex : a->potion_tex) gs_texture_destroy(tex);
			a->potion_tex.clear();
		}
	};
	load_potion("effect_");
	if (a->potion_tex.empty()) load_potion("spell_");
	if (a->potion_tex.empty())
		for (int i = 0; i < 8; ++i) a->potion_tex.push_back(make_potion_fallback(i));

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


// Vanilla-style effect particles: about 10 per second inside the body, rising slowly,
// living 0.4 to 2 seconds and stepping through the 8 swirl frames as they age.
void potion_update(Avatar *a, float dt)
{
	if (a->potion_on && a->potion_n > 0 && !a->potion_tex.empty()) {
		a->potion_emit += dt * 10.f * a->potion_density * (a->potion_faint ? 0.4f : 1.f) * (a->invisible ? 0.133f : 1.f);
		while (a->potion_emit >= 1.f) {
			a->potion_emit -= 1.f;
			if (a->potion_p.size() >= 400) continue;
			Particle p{};
			p.x = rnd(-5.f, 5.f);
			p.y = rnd(1.f, 31.f);
			p.z = rnd(-4.f, 4.f);
			p.vx = rnd(-2.f, 2.f);
			p.vz = rnd(-2.f, 2.f);
			p.maxlife = p.life = (8.f / (rnd(0.f, 1.f) * 0.8f + 0.2f)) / 20.f;
			p.size = rnd(0.8f, 1.2f);
			p.seed = rnd(0.75f, 1.f);
			a->potion_p.push_back(p);
		}
	} else {
		a->potion_emit = 0.f;
	}
	for (size_t i = 0; i < a->potion_p.size();) {
		Particle &p = a->potion_p[i];
		p.life -= dt;
		if (p.life <= 0.f) {
			p = a->potion_p.back();
			a->potion_p.pop_back();
			continue;
		}
		p.vy += (25.6f - 0.82f * p.vy) * dt;
		p.vx -= 0.82f * p.vx * dt;
		p.vz -= 0.82f * p.vz * dt;
		p.x += p.vx * dt;
		p.y += p.vy * dt;
		p.z += p.vz * dt;
		++i;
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
	h.flatLayer.clear();
	h.handheld = false;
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
	static const char *const exact[] = {"stick", "blaze_rod", "breeze_rod", "bone", "fishing_rod", "mace", "brush"};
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

static gs_texture_t *model_texture(HeldItem &h,const std::string &ref,const std::string &root,int depth=0)
{
	if(ref.empty()||depth>10)return nullptr;
	if(ref[0]=='#'){const std::string key=ref.substr(1);auto c=h.faceTextures.find("var:"+key);if(c!=h.faceTextures.end())return c->second;auto i=h.textureVariables.find(key);if(i==h.textureVariables.end())return nullptr;gs_texture_t *t=model_texture(h,i->second,root,depth+1);h.faceTextures["var:"+key]=t;return t;}
	const std::string base=mc_strip_namespace(ref);auto c=h.faceTextures.find("path:"+base);if(c!=h.faceTextures.end())return c->second;
	const std::string paths[]={root+"/"+base+".png",root+"/item/"+base+".png",root+"/block/"+base+".png",root+"/textures/"+base+".png",root+"/"+base+"/"+base.substr(base.find_last_of('/')==std::string::npos?0:base.find_last_of('/')+1)+".png"};
	for(const std::string &p:paths)if(QFile::exists(QString::fromUtf8(p.c_str()))){gs_texture_t *t=gs_texture_create_from_file(p.c_str());if(t){h.faceTextures["path:"+base]=t;return t;}}
	return nullptr;
}

static std::string model_id_path(std::string id)
{
	id = mc_strip_namespace(id);
	while (!id.empty() && id[0] == '/') id.erase(id.begin());
	return id;
}

static bool parse_model_json(HeldItem &h, const std::string &path, const std::string &modelRoot, int depth = 0)
{
	if (depth > 12) return false;
	std::ifstream f(path, std::ios::binary);
	if (!f) return false;
	std::ostringstream ss;
	ss << f.rdbuf();
	const std::string data = ss.str();
	if (data.empty()) return false;
	JsonValue root;
	JsonParser parser(data);
	if (!parser.parse(root) || root.type != JsonValue::OBJ) return false;

	const JsonValue *parent = root.get("parent");
	if (parent && parent->type == JsonValue::STR && !parent->str.empty()) {
		const std::string ps = mc_strip_namespace(parent->str);
		if (ps.rfind("item/handheld", 0) == 0) h.handheld = true;
		if (ps.rfind("builtin/", 0) != 0) {
			const std::string pp = modelRoot + "/" + ps + ".json";
			if (QFile::exists(QString::fromUtf8(pp.c_str()))) parse_model_json(h, pp, modelRoot, depth + 1);
		}
	}

	if (const JsonValue *tx = root.get("textures")) {
		if (tx->type == JsonValue::OBJ) {
			for (const auto &kv : tx->obj) {
				if (kv.second.type == JsonValue::STR) {
					h.textureVariables[kv.first] = kv.second.str;
				} else if (kv.second.type == JsonValue::OBJ) {
					const JsonValue *sprite = kv.second.get("sprite");
					if (sprite && sprite->type == JsonValue::STR) h.textureVariables[kv.first] = sprite->str;
				}
			}
		}
	}

	if (const JsonValue *dp = root.get("display")) {
		if (dp->type == JsonValue::OBJ) {
			for (const auto &kv : dp->obj) {
				if (kv.second.type != JsonValue::OBJ) continue;
				DisplayTransform d;
				auto read3 = [&](const char *key, float *dst) {
					const JsonValue *v = kv.second.get(key);
					if (v && v->type == JsonValue::ARR && v->arr.size() == 3)
						for (int i = 0; i < 3; i++)
							if (v->arr[i].type == JsonValue::NUM) dst[i] = (float)v->arr[i].n;
				};
				read3("rotation", d.rotation);
				read3("translation", d.translation);
				read3("scale", d.scale);
				h.display[kv.first] = d;
			}
		}
	}

	if (const JsonValue *els = root.get("elements")) {
		if (els->type == JsonValue::ARR) {
			h.elements.clear();
			for (const JsonValue &v : els->arr) {
				if (v.type != JsonValue::OBJ) continue;
				ModelElement e;
				auto read3 = [&](const char *key, float *dst) {
					const JsonValue *arr = v.get(key);
					if (arr && arr->type == JsonValue::ARR && arr->arr.size() == 3)
						for (int i = 0; i < 3; i++)
							if (arr->arr[i].type == JsonValue::NUM) dst[i] = (float)arr->arr[i].n;
				};
				read3("from", e.from);
				read3("to", e.to);
				if (const JsonValue *r = v.get("rotation")) {
					e.hasRotation = true;
					const JsonValue *o = r->get("origin");
					if (o && o->type == JsonValue::ARR && o->arr.size() == 3)
						for (int i = 0; i < 3; i++)
							if (o->arr[i].type == JsonValue::NUM) e.rotOrigin[i] = (float)o->arr[i].n;
					std::string axis = r->string("axis", "y");
					if (!axis.empty()) e.rotAxis = axis[0];
					e.rotAngle = (float)r->number("angle", 0);
				}
				const JsonValue *faces = v.get("faces");
				if (faces && faces->type == JsonValue::OBJ) {
					for (const auto &fk : faces->obj) {
						if (fk.second.type != JsonValue::OBJ) continue;
						ModelFace face;
						face.texture = fk.second.string("texture", "");
						face.rotation = (int)fk.second.number("rotation", 0);
						face.tinted = fk.second.number("tintindex", -1.0) >= 0.0;
						const JsonValue *uv = fk.second.get("uv");
						if (uv && uv->type == JsonValue::ARR && uv->arr.size() == 4) {
							face.explicitUV = true;
							for (int i = 0; i < 4; i++)
								if (uv->arr[i].type == JsonValue::NUM) face.uv[i] = (float)uv->arr[i].n;
						}
						e.faces[fk.first] = face;
					}
				}
				h.elements.push_back(std::move(e));
			}
		}
	}
	h.is3D = !h.elements.empty();
	return h.is3D;
}

static void add_box_elem(HeldItem &h, const char *tex, float u, float v, float w, float hh, float d,
			 float x0, float y0, float z0, float grow, bool frontNorth, float ref = 64.f)
{
	ModelElement e;
	e.from[0] = x0 - grow;
	e.from[1] = y0 - grow;
	e.from[2] = z0 - grow;
	e.to[0] = x0 + w + grow;
	e.to[1] = y0 + hh + grow;
	e.to[2] = z0 + d + grow;

	const float fr[4] = {u + d, v + d, u + d + w, v + d + hh};
	const float bk[4] = {u + 2.f * d + w, v + d, u + 2.f * d + 2.f * w, v + d + hh};
	const float sl[4] = {u, v + d, u + d, v + d + hh};
	const float sr[4] = {u + d + w, v + d, u + 2.f * d + w, v + d + hh};
	const float tp[4] = {u + d, v, u + d + w, v + d};
	const float bt[4] = {u + d + w, v, u + d + 2.f * w, v + d};

	auto set = [&](const char *side, const float *r, int rot) {
		ModelFace f;
		f.texture = tex;
		f.uvScale = ref;
		f.explicitUV = true;
		f.rotation = rot;
		for (int i = 0; i < 4; ++i) f.uv[i] = r[i];
		e.faces[side] = f;
	};
	if (frontNorth) {
		set("north", fr, 0);
		set("south", bk, 0);
		set("east", sl, 0);
		set("west", sr, 0);
		set("up", tp, 180);
		set("down", bt, 180);
	} else {
		set("south", fr, 0);
		set("north", bk, 0);
		set("west", sl, 0);
		set("east", sr, 0);
		set("up", tp, 0);
		set("down", bt, 0);
	}
	h.elements.push_back(std::move(e));
	h.is3D = true;
}

static void make_player_head_model(HeldItem &h)
{
	h.elements.clear();
	h.textureVariables.clear();
	h.faceTextures.clear();
	h.useAvatarSkin = true;
	h.specialKind = "player_head";
	add_box_elem(h, "#avatar_skin", 0.f, 0.f, 8.f, 8.f, 8.f, 4.f, 0.f, 4.f, 0.f, true);
	add_box_elem(h, "#avatar_skin", 32.f, 0.f, 8.f, 8.f, 8.f, 4.f, 0.f, 4.f, 0.5f, true);
	h.mode = 5;
	h.is3D = true;
}

static void make_chest_model(HeldItem &h, const std::string &texture)
{
	h.elements.clear();
	h.specialKind = "chest";
	h.textureVariables["chest"] = texture;
	add_box_elem(h, "#chest", 0.f, 19.f, 14.f, 10.f, 14.f, 1.f, 0.f, 1.f, 0.f, false);
	add_box_elem(h, "#chest", 0.f, 0.f, 14.f, 5.f, 14.f, 1.f, 9.f, 1.f, 0.01f, false);
	add_box_elem(h, "#chest", 0.f, 0.f, 2.f, 4.f, 1.f, 7.f, 7.f, 15.f, 0.f, false);
	h.mode = 5;
}

static void make_trident_model(HeldItem &h)
{
	h.elements.clear();
	h.specialKind = "trident";
	h.textureVariables["trident"] = "minecraft:entity/trident";
	add_box_elem(h, "#trident", 0.f, 6.f, 1.f, 25.f, 1.f, 7.5f, -19.f, 7.5f, 0.f, false, 32.f);
	add_box_elem(h, "#trident", 4.f, 0.f, 3.f, 2.f, 1.f, 6.5f, 6.f, 7.5f, 0.f, false, 32.f);
	add_box_elem(h, "#trident", 4.f, 3.f, 1.f, 4.f, 1.f, 5.5f, 7.f, 7.5f, 0.f, false, 32.f);
	add_box_elem(h, "#trident", 0.f, 0.f, 1.f, 4.f, 1.f, 7.5f, 8.f, 7.5f, 0.f, false, 32.f);
	add_box_elem(h, "#trident", 4.f, 3.f, 1.f, 4.f, 1.f, 9.5f, 7.f, 7.5f, 0.f, false, 32.f);
	h.mode = 5;
}

static void make_bed_model(HeldItem &h, const std::string &texture)
{
	h.elements.clear();
	h.specialKind = "bed";
	h.textureVariables["bed"] = texture;
	auto face = [](ModelElement &e, const char *side, float a, float b, float c, float d, int rot) {
		ModelFace f;
		f.texture = "#bed";
		f.uvScale = 64.f;
		f.explicitUV = true;
		f.rotation = rot;
		f.uv[0] = a;
		f.uv[1] = b;
		f.uv[2] = c;
		f.uv[3] = d;
		e.faces[side] = f;
	};
	auto piece = [&](float u, float v, float z0) {
		ModelElement e;
		e.from[0] = 0.f;
		e.from[1] = 3.f;
		e.from[2] = z0;
		e.to[0] = 16.f;
		e.to[1] = 9.f;
		e.to[2] = z0 + 16.f;
		face(e, "up", u + 6.f, v + 6.f, u + 22.f, v + 22.f, 0);
		face(e, "down", u + 28.f, v + 6.f, u + 44.f, v + 22.f, 0);
		face(e, "north", u + 6.f, v, u + 22.f, v + 6.f, 180);
		face(e, "south", u + 22.f, v, u + 38.f, v + 6.f, 180);
		face(e, "west", u, v + 6.f, u + 6.f, v + 22.f, 270);
		face(e, "east", u + 22.f, v + 6.f, u + 28.f, v + 22.f, 90);
		h.elements.push_back(std::move(e));
	};
	piece(0.f, 0.f, 0.f);
	piece(0.f, 22.f, 16.f);
	const float lx[2] = {0.f, 13.f};
	const float lz[2] = {0.f, 29.f};
	for (int i = 0; i < 2; ++i)
		for (int j = 0; j < 2; ++j)
			add_box_elem(h, "#bed", 50.f, 6.f, 3.f, 3.f, 3.f, lx[i], 0.f, lz[j], 0.f, false);
	h.mode = 5;
	h.is3D = true;
}

static bool resolve_item_model_node(HeldItem &h, const JsonValue &node, const std::string &root, int depth = 0)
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
		if (!QFile::exists(QString::fromUtf8(path.c_str()))) return false;
		if (parse_model_json(h, path, root + "/models")) return true;
		auto it = h.textureVariables.find("layer0");
		if (it != h.textureVariables.end()) {
			h.flatLayer = mc_strip_namespace(it->second);
			return true;
		}
		return false;
	}
	if (type == "composite") {
		const JsonValue *models = node.get("models");
		if (!models || models->type != JsonValue::ARR) return false;
		bool any = false;
		for (const JsonValue &child : models->arr) {
			HeldItem part;
			if (!resolve_item_model_node(part, child, root, depth + 1) || !part.is3D) continue;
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
			if (kind == "dragon") return !h.elements.empty();
			std::string tex = special->string("texture");
			if (tex.empty()) {
				if (kind == "wither_skeleton") tex = "entity/wither_skeleton/wither_skeleton";
				else if (kind == "zombie") tex = "entity/zombie/zombie";
				else if (kind == "creeper") tex = "entity/creeper/creeper";
				else if (kind == "piglin") tex = "entity/piglin/piglin";
				else tex = "entity/skeleton/skeleton";
			} else {
				tex = mc_strip_namespace(tex);
				if (tex.rfind("entity/", 0) != 0) tex = "entity/" + tex;
			}
			h.elements.clear();
			h.textureVariables["head"] = "minecraft:" + tex;
			if (kind == "piglin") add_box_elem(h, "#head", 0.f, 0.f, 10.f, 8.f, 8.f, 3.f, 0.f, 4.f, 0.f, true);
			else add_box_elem(h, "#head", 0.f, 0.f, 8.f, 8.f, 8.f, 4.f, 0.f, 4.f, 0.f, true);
			h.mode = 5;
			return true;
		}
		if (specialType == "chest") {
			std::string tex = mc_strip_namespace(special->string("texture", "normal"));
			if (tex.rfind("entity/chest/", 0) != 0) {
				if (tex.rfind("chest/", 0) == 0) tex = "entity/" + tex;
				else tex = "entity/chest/" + tex;
			}
			make_chest_model(h, "minecraft:" + tex);
			return true;
		}
		if (specialType == "bed") {
			std::string tex = mc_strip_namespace(special->string("texture", "white"));
			if (tex.rfind("entity/", 0) != 0) tex = "entity/bed/" + tex;
			make_bed_model(h, "minecraft:" + tex);
			return true;
		}
		if (specialType == "trident") {
			make_trident_model(h);
			return true;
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
	h.flatLayer.clear();
	h.handheld = false;
	h.is3D = false;
	if (!resolve_item_model_node(h, *model, root)) return false;
	if (h.is3D) {
		h.mode = 5;
		return true;
	}
	return false;
}

static void emit_model_face(const ModelElement &el, const std::string &side, const ModelFace &mf,
			    float texW = 0.f, float texH = 0.f)
{
	float c[8][3];
	for (int x = 0; x < 2; x++)
		for (int y = 0; y < 2; y++)
			for (int z = 0; z < 2; z++) {
				int i = x * 4 + y * 2 + z;
				c[i][0] = x ? el.to[0] : el.from[0];
				c[i][1] = y ? el.to[1] : el.from[1];
				c[i][2] = z ? el.to[2] : el.from[2];
			}

	if (el.hasRotation && std::fabs(el.rotAngle) > 0.0001f) {
		float ang = el.rotAngle * kPi / 180.f;
		float cs = std::cos(ang), sn = std::sin(ang);
		for (auto &v : c) {
			float x = v[0] - el.rotOrigin[0];
			float y = v[1] - el.rotOrigin[1];
			float z = v[2] - el.rotOrigin[2];
			float nx = x, ny = y, nzv = z;
			if (el.rotAxis == 'x') { ny = y * cs - z * sn; nzv = y * sn + z * cs; }
			else if (el.rotAxis == 'y') { nx = x * cs + z * sn; nzv = -x * sn + z * cs; }
			else { nx = x * cs - y * sn; ny = x * sn + y * cs; }
			v[0] = nx + el.rotOrigin[0];
			v[1] = ny + el.rotOrigin[1];
			v[2] = nzv + el.rotOrigin[2];
		}
	}

	int ids[4];
	if (side == "north") { int a[] = {6, 2, 0, 4}; std::copy(a, a + 4, ids); }
	else if (side == "south") { int a[] = {3, 7, 5, 1}; std::copy(a, a + 4, ids); }
	else if (side == "east") { int a[] = {7, 6, 4, 5}; std::copy(a, a + 4, ids); }
	else if (side == "west") { int a[] = {2, 3, 1, 0}; std::copy(a, a + 4, ids); }
	else if (side == "up") { int a[] = {2, 6, 7, 3}; std::copy(a, a + 4, ids); }
	else { int a[] = {0, 4, 5, 1}; std::copy(a, a + 4, ids); }

	float uv[4];
	if (mf.explicitUV) { for (int i = 0; i < 4; i++) uv[i] = mf.uv[i]; }
	else if (side == "north") { uv[0] = 16.f - el.to[0]; uv[1] = 16.f - el.to[1]; uv[2] = 16.f - el.from[0]; uv[3] = 16.f - el.from[1]; }
	else if (side == "south") { uv[0] = el.from[0]; uv[1] = 16.f - el.to[1]; uv[2] = el.to[0]; uv[3] = 16.f - el.from[1]; }
	else if (side == "west") { uv[0] = el.from[2]; uv[1] = 16.f - el.to[1]; uv[2] = el.to[2]; uv[3] = 16.f - el.from[1]; }
	else if (side == "east") { uv[0] = 16.f - el.to[2]; uv[1] = 16.f - el.to[1]; uv[2] = 16.f - el.from[2]; uv[3] = 16.f - el.from[1]; }
	else if (side == "up") { uv[0] = el.from[0]; uv[1] = el.from[2]; uv[2] = el.to[0]; uv[3] = el.to[2]; }
	else { uv[0] = el.from[0]; uv[1] = 16.f - el.to[2]; uv[2] = el.to[0]; uv[3] = 16.f - el.from[2]; }

	V3 p[4];
	for (int i = 0; i < 4; i++)
		p[i] = {c[ids[i]][0] - 8.f, c[ids[i]][1] - 8.f, c[ids[i]][2] - 8.f};

	const float su = std::max(1.f, mf.uvScale);
	float sv = su;
	if (texW > 0.f && texH > 0.f) sv = su * texH / texW;
	float u[4] = {uv[0] / su, uv[2] / su, uv[2] / su, uv[0] / su};
	float v[4] = {uv[1] / sv, uv[1] / sv, uv[3] / sv, uv[3] / sv};
	int turns = ((mf.rotation % 360) + 360) % 360 / 90;
	for (int r = 0; r < turns; r++) {
		float ou[4], ov[4];
		for (int i = 0; i < 4; i++) { ou[i] = u[(i + 3) % 4]; ov[i] = v[(i + 3) % 4]; }
		std::copy(ou, ou + 4, u);
		std::copy(ov, ov + 4, v);
	}
	tri_vert(p[0], u[0], v[0]);
	tri_vert(p[1], u[1], v[1]);
	tri_vert(p[2], u[2], v[2]);
	tri_vert(p[0], u[0], v[0]);
	tri_vert(p[2], u[2], v[2]);
	tri_vert(p[3], u[3], v[3]);
}

void load_held(Avatar *a, int slot)
{
	clear_held(a, slot);
	HeldItem &h = a->held[slot];
	if (h.name.empty() || a->item_dir.empty()) return;

	if (load_item_definition(h, a->item_dir)) {
		int missing = 0, total = 0;
		for (const ModelElement &el : h.elements)
			for (const auto &fk : el.faces) {
				if (h.useAvatarSkin || fk.second.texture == "#avatar_skin") continue;
				++total;
				if (!model_texture(h, fk.second.texture, a->item_dir)) ++missing;
			}
		obs_log(LOG_INFO, "[skin-avatar] held item '%s': %d element(s), special '%s', %d of %d face(s) missing a texture, display transform %s",
			h.name.c_str(), (int)h.elements.size(), h.specialKind.c_str(), missing, total,
			h.display.count("thirdperson_righthand") ? "found" : "none");
		return;
	}
	obs_log(LOG_INFO, "[skin-avatar] held item '%s': no 3D model resolved from items/%s.json, falling back", h.name.c_str(), h.name.c_str());

	static const std::map<std::string, std::string> models = {
		{"trident", "item/trident_in_hand"}, {"spyglass", "item/spyglass_in_hand"},
		{"crossbow", "item/crossbow_standby"}, {"bow", "item/bow"},
		{"chest", "block/chest"}, {"trapped_chest", "block/trapped_chest"},
		{"ender_chest", "block/ender_chest"}
	};
	auto modelIt = models.find(h.name);
	if (modelIt != models.end()) {
		const std::string modelPath = a->item_dir + "/models/" + modelIt->second + ".json";
		if (QFile::exists(QString::fromUtf8(modelPath.c_str())) &&
		    parse_model_json(h, modelPath, a->item_dir + "/models")) {
			h.mode = 5;
			return;
		}
	}
	if (h.name == "player_head") {
		make_player_head_model(h);
		return;
	}

	std::string base = a->item_dir;
	if (base.back() != '/' && base.back() != '\\') base += '/';
	const std::string n = h.name;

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
	std::vector<std::string> item_paths;
	if (!h.flatLayer.empty()) {
		item_paths.push_back(base + h.flatLayer + ".png");
		item_paths.push_back(base + "textures/" + h.flatLayer + ".png");
	}
	item_paths.push_back(base + "item/" + n + ".png");
	item_paths.push_back(base + "textures/item/" + n + ".png");
	item_paths.push_back(base + "item/" + n + "_00.png");
	item_paths.push_back(base + n + ".png");
	std::string path = first_existing(item_paths, img);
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
	h.mode = (!from_block && (h.handheld || is_handheld_item(n))) ? 1 : 2;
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
	case 14: {
		float s = 0.5f + 0.5f * std::sin(t * 1.3f);
		p.arx = p.alx = -2.9f * (0.4f + 0.6f * s);
		p.arz = -0.35f;
		p.alz = 0.35f;
		p.elr = p.ell = -0.1f;
		p.lean = -0.14f * s;
		p.hp = -0.3f * s;
		p.lift = 0.5f * s;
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

	a->potion_on = obs_data_get_bool(s, "potion_fx");
	a->potion_density = (float)obs_data_get_double(s, "potion_density");
	a->potion_faint = obs_data_get_bool(s, "potion_faint");
	{
		std::string list = obs_data_get_string(s, "potion_effects");
		if (a->link_on) {
			const std::string lk = obs_data_get_string(s, "potion_link");
			if (!lk.empty()) list += (list.empty() ? "" : ",") + lk;
		}
		parse_potion_colors(list, a->potion_colors);
		std::string low = list;
		for (char &ch : low) ch = (char)std::tolower((unsigned char)ch);
		a->invisible = obs_data_get_bool(s, "invisible") || low.find("invisibility") != std::string::npos;
		a->potion_n = (int)a->potion_colors.size();
		float sr = 0.f, sg = 0.f, sb = 0.f;
		for (uint32_t c : a->potion_colors) {
			sr += (float)((c >> 16) & 0xFF) / 255.f;
			sg += (float)((c >> 8) & 0xFF) / 255.f;
			sb += (float)(c & 0xFF) / 255.f;
		}
		if (a->potion_n > 0) {
			a->potion_rgb[0] = sr / (float)a->potion_n;
			a->potion_rgb[1] = sg / (float)a->potion_n;
			a->potion_rgb[2] = sb / (float)a->potion_n;
		}
	}

	a->shadow_on = obs_data_get_bool(s, "shadow_on");
	a->shadow_strength = (float)obs_data_get_double(s, "shadow_strength");
	a->shadow_size = (float)obs_data_get_double(s, "shadow_size");
	a->body_follow = (float)obs_data_get_double(s, "body_follow");
	a->squash_amount = (float)obs_data_get_double(s, "squash");
	a->idle_on = obs_data_get_bool(s, "idle_on");
	a->idle_delay = (float)obs_data_get_double(s, "idle_delay");
	a->visemes = obs_data_get_bool(s, "mouth_visemes");
	a->vis_f1 = (float)obs_data_get_double(s, "vis_f1");
	a->vis_front = (float)obs_data_get_double(s, "vis_front");
	a->vis_back = (float)obs_data_get_double(s, "vis_back");
	a->vis_hiss = (float)obs_data_get_double(s, "vis_hiss");
	a->vis_debug = obs_data_get_bool(s, "vis_debug");
	a->auto_range = obs_data_get_bool(s, "auto_range");
	a->vis_soft = (float)obs_data_get_double(s, "vis_soft");
	a->vis_hold_ms = (float)obs_data_get_double(s, "vis_hold_ms");
	a->glint_strength = (float)obs_data_get_double(s, "glint_strength");
	a->glint_speed = (float)obs_data_get_double(s, "glint_speed");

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
	if (item_dir != a->glint_dir) {
		a->glint_dir = item_dir;
		obs_enter_graphics();
		load_glints(a);
		obs_leave_graphics();
	}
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
	obs_data_set_default_bool(s, "potion_fx", true);
	obs_data_set_default_string(s, "potion_effects", "");
	obs_data_set_default_string(s, "potion_link", "");
	obs_data_set_default_double(s, "potion_density", 1.0);
	obs_data_set_default_bool(s, "potion_faint", false);
	obs_data_set_default_bool(s, "invisible", false);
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

	obs_data_set_default_bool(s, "shadow_on", true);
	obs_data_set_default_double(s, "shadow_strength", 0.6);
	obs_data_set_default_double(s, "shadow_size", 1.0);
	obs_data_set_default_double(s, "body_follow", 0.35);
	obs_data_set_default_double(s, "squash", 1.0);
	obs_data_set_default_bool(s, "idle_on", true);
	obs_data_set_default_double(s, "idle_delay", 8.0);
	obs_data_set_default_bool(s, "mouth_visemes", true);
	obs_data_set_default_double(s, "vis_f1", 0.5);
	obs_data_set_default_double(s, "vis_front", 0.6);
	obs_data_set_default_double(s, "vis_back", 0.4);
	obs_data_set_default_double(s, "vis_hiss", 0.35);
	obs_data_set_default_bool(s, "vis_debug", false);
	obs_data_set_default_bool(s, "auto_range", true);
	obs_data_set_default_double(s, "vis_soft", 0.4);
	obs_data_set_default_double(s, "vis_hold_ms", 70.0);
	obs_data_set_default_double(s, "glint_strength", 0.75);
	obs_data_set_default_double(s, "glint_speed", 0.5);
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
	obs_properties_add_float_slider(cur, "body_follow", "Torso follows the look direction", 0.0, 1.0, 0.05);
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
					  "Walk", "Run", "Stretch"};
	for (int i = 0; i < kPoseCount; i++) obs_property_list_add_int(po, pnames[i], i);
	obs_properties_add_bool(pg, "sitting", "Sitting (overrides pose)");
	obs_property_t *ex = obs_properties_add_list(pg, "expression", "Expression", OBS_COMBO_TYPE_LIST,
						     OBS_COMBO_FORMAT_INT);
	const char *enames[kExprCount] = {"None", "Blush", "Sweat drop", "Tears", "Anger mark", "Gloom", "Tired", "Wink",
					  "Surprised", "Hearts"};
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
	obs_properties_add_bool(mouth, "mouth_visemes", "Block mouth shapes (ah / oh / oo / ee / eh / ss)");
	obs_properties_add_bool(mouth, "auto_range", "Auto mouth range (adapts to how loud you are)");
	obs_properties_add_float_slider(mouth, "vis_f1", "Open vowels (ah / eh) above openness", 0.1, 0.9, 0.05);
	obs_properties_add_float_slider(mouth, "vis_front", "Front vowels (ee / eh) above frontness", 0.3, 0.95, 0.05);
	obs_properties_add_float_slider(mouth, "vis_back", "Back vowels (oh / oo) below frontness", 0.05, 0.7, 0.05);
	obs_properties_add_float_slider(mouth, "vis_hiss", "Hiss (ss) above hissiness", 0.05, 0.9, 0.05);
	obs_properties_add_bool(mouth, "vis_debug", "Log viseme detection (OBS log)");
	obs_properties_add_float_slider(mouth, "vis_soft", "Soft shapes (oo / eh) below loudness", 0.1, 0.8, 0.05);
	obs_properties_add_float_slider(mouth, "vis_hold_ms", "Shape hold time (ms)", 20.0, 200.0, 5.0);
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
	obs_properties_t *pt = obs_properties_create();
	obs_properties_add_bool(pt, "potion_fx", "Emit potion effect particles");
	obs_properties_add_bool(pt, "invisible", "Invisible (hides the player, keeps armor and held items; also on when an invisibility effect is listed)");
	obs_properties_add_text(pt, "potion_effects", "Effects (names or #hex, e.g. speed, regeneration)", OBS_TEXT_DEFAULT);
	obs_properties_add_float_slider(pt, "potion_density", "Amount", 0.2, 3.0, 0.05);
	obs_properties_add_bool(pt, "potion_faint", "Faint (beacon style)");
	obs_properties_add_group(p, "potion_group", "Potion effects (also read from the Minecraft link)", OBS_GROUP_NORMAL, pt);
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

	obs_properties_t *sg = obs_properties_create();
	obs_properties_add_bool(sg, "shadow_on", "Ground shadow");
	obs_properties_add_float_slider(sg, "shadow_strength", "Shadow strength", 0.0, 1.0, 0.05);
	obs_properties_add_float_slider(sg, "shadow_size", "Shadow size", 0.5, 2.0, 0.05);
	obs_properties_add_float_slider(sg, "glint_strength", "Enchant glint strength", 0.0, 1.0, 0.05);
	obs_properties_add_float_slider(sg, "glint_speed", "Enchant glint speed", 0.0, 1.0, 0.05);
	obs_properties_add_group(p, "shadow_group", "Shadow and glint", OBS_GROUP_NORMAL, sg);

	obs_properties_t *tg = obs_properties_create();
	obs_properties_add_bool(tg, "mc_assets_auto", "Download textures from Mojang automatically (needs internet once)");
	obs_properties_add_text(tg, "mc_assets_version", "Minecraft version (blank = latest)", OBS_TEXT_DEFAULT);
	obs_properties_add_path(tg, "assets_dir", "Or use an extracted textures folder", OBS_PATH_DIRECTORY, nullptr, nullptr);
	obs_properties_add_button(tg, "assets_now", "Download / refresh now", assets_refresh_clicked);
	obs_properties_add_group(p, "assets_group", "Minecraft textures (items, armor, particles)", OBS_GROUP_NORMAL, tg);

	obs_properties_t *mg = obs_properties_create();
	obs_properties_add_float_slider(mg, "squash", "Squash and stretch", 0.0, 2.0, 0.05);
	obs_properties_add_bool(mg, "idle_on", "Idle behaviors when quiet");
	obs_properties_add_float_slider(mg, "idle_delay", "Quiet time before idling (s)", 2.0, 60.0, 0.5);
	obs_properties_add_group(p, "motion_group", "Body motion", OBS_GROUP_NORMAL, mg);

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
	a->shadow_tex = make_shadow_texture();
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
	if (a->shadow_tex) gs_texture_destroy(a->shadow_tex);
	if (a->glint_item) gs_texture_destroy(a->glint_item);
	if (a->glint_entity) gs_texture_destroy(a->glint_entity);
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
	float range = a->range_db;
	if (a->auto_range) {
		if (db > a->peak_db) a->peak_db = db;
		else a->peak_db -= dt * 1.5f;
		a->peak_db = std::max(a->peak_db, a->thr_db + 10.f);
		range = std::clamp(a->peak_db - a->thr_db, 10.f, 60.f);
	}
	float target = std::clamp((db - a->thr_db) / std::max(1.f, range), 0.f, 1.f);
	float rate = target > a->open ? 28.f : 12.f;
	a->open += (target - a->open) * std::min(1.f, dt * rate);

	// Viseme classification from vowel resonances (F1 openness, F2 frontness) and hiss.
	// Positions are normalised against your recent range so every voice gets the full spread.
	// 0 closed, 1 ah, 2 oh, 3 ee, 4 oo, 5 eh, 6 ss
	{
		const float k = std::min(1.f, dt * 15.f);
		a->f1_s += (a->f1c.load() - a->f1_s) * k;
		a->f2_s += (a->f2c.load() - a->f2_s) * k;
		a->hiss_s += (a->hiss.load() - a->hiss_s) * k;
		a->vis_hold -= dt;

		const bool voiced = a->open > 0.15f && a->hiss_s < a->vis_hiss;
		auto track = [&](float c, float &lo, float &hi, float min_span) {
			if (c < lo) lo = c;
			else lo += (c - lo) * std::min(1.f, dt * 0.08f);
			if (c > hi) hi = c;
			else hi += (c - hi) * std::min(1.f, dt * 0.08f);
			if (hi - lo < min_span) {
				const float mid = (hi + lo) * 0.5f;
				lo = mid - min_span * 0.5f;
				hi = mid + min_span * 0.5f;
			}
		};
		if (voiced) {
			track(a->f1_s, a->f1_lo, a->f1_hi, 200.f);
			track(a->f2_s, a->f2_lo, a->f2_hi, 500.f);
		}
		const float p1 = std::clamp((a->f1_s - a->f1_lo) / (a->f1_hi - a->f1_lo), 0.f, 1.f);
		const float p2 = std::clamp((a->f2_s - a->f2_lo) / (a->f2_hi - a->f2_lo), 0.f, 1.f);

		int want = 0;
		if (a->open > 0.12f) {
			const bool soft = a->open < a->vis_soft;
			const bool open_v = p1 >= a->vis_f1;
			if (a->hiss_s > a->vis_hiss) want = 6;
			else if (p2 >= a->vis_front) want = open_v ? 5 : 3;
			else if (p2 <= a->vis_back) want = open_v ? 1 : (soft ? 4 : 2);
			else want = open_v ? 1 : 5;
		}
		if (want != a->vis && (a->vis_hold <= 0.f || want == 0)) {
			a->vis = want;
			a->vis_hold = a->vis_hold_ms / 1000.f;
		}
		if (a->vis_debug) {
			a->vis_log -= dt;
			if (a->vis_log <= 0.f) {
				a->vis_log = 0.4f;
				obs_log(LOG_INFO, "[skin-avatar] viseme f1=%.0f(%.2f) f2=%.0f(%.2f) hiss=%.2f open=%.2f -> %d",
					a->f1_s, p1, a->f2_s, p2, a->hiss_s, a->open, a->vis);
			}
		}
	}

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

	{
		const bool quiet = a->open < 0.05f && a->talk < 0.06f;
		if (!a->idle_on || !quiet || a->pose != 0 || a->sitting) {
			a->silent = 0.f;
			a->idle_pose = -1;
			a->idle_left = 0.f;
			a->idle_next = 0.f;
		} else {
			a->silent += dt;
			if (a->idle_pose >= 0) {
				a->idle_left -= dt;
				if (a->idle_left <= 0.f) {
					a->idle_pose = -1;
					a->idle_next = rnd(a->idle_delay * 0.4f, a->idle_delay * 0.9f);
				}
			} else if (a->silent >= a->idle_delay) {
				a->idle_next -= dt;
				if (a->idle_next <= 0.f) {
					const float r = rnd(0.f, 1.f);
					if (a->silent > a->idle_delay * 6.f && r < 0.5f) {
						a->idle_pose = 8;
						a->idle_left = rnd(12.f, 24.f);
					} else if (a->silent > a->idle_delay * 3.f && r < 0.45f) {
						a->idle_pose = 1;
						a->idle_left = rnd(10.f, 20.f);
					} else {
						static const int opts[3] = {14, 4, 7};
						a->idle_pose = opts[(int)rnd(0.f, 2.99f)];
						a->idle_left = rnd(3.f, 6.f);
					}
				}
			}
		}
		a->eff_pose = a->sitting ? 1 : (a->idle_pose >= 0 ? a->idle_pose : a->pose);
	}

	Pose tg = pose_target(a->eff_pose, t);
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

	{
		const float yb = a->cur.lift + std::clamp(a->bob.x, -1.5f, 3.f);
		const float vy = (yb - a->prev_yb) / std::max(dt, 0.001f);
		if (a->prev_yb > 0.2f && yb <= 0.2f && vy < -3.f)
			a->sq.v += std::clamp(vy * 0.1f, -2.4f, 0.f) * a->squash_amount;
		const float st = std::min(0.14f, std::fabs(vy) * 0.006f) * a->squash_amount;
		a->sq.step(st, 140.f, 9.f, dt);
		a->sq.x = std::clamp(a->sq.x, -0.3f, 0.3f);
		a->prev_yb = yb;
	}

	const float bf = std::clamp(a->body_follow, 0.f, 1.f);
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
			const float wide = (a->idle_on && a->silent > a->idle_delay) ? 2.2f : 1.f;
			float r = rnd(0.f, 1.f);
			if (r < 0.45f) {
				a->gaze_x = 0; a->gaze_y = 0;
				a->look_yaw = rnd(-0.06f, 0.06f) * a->sway;
				a->look_pitch = rnd(-0.03f, 0.04f) * a->sway;
				a->look_roll = rnd(-0.04f, 0.04f) * a->sway;
			} else {
				a->gaze_x = r < 0.72f ? -1 : 1;
				a->gaze_y = rnd(0.f, 1.f) < 0.3f ? (rnd(0.f, 1.f) < 0.5f ? -1 : 1) : 0;
				a->look_yaw = a->gaze_x * rnd(0.08f, 0.22f) * a->sway * wide;
				a->look_pitch = a->gaze_y * 0.07f * a->sway;
				a->look_roll = -a->gaze_x * 0.04f * a->sway;
			}
		}
	}
	a->hy.step(a->look_yaw * (1.f - bf) + nz(t * 0.5f, 1.f) * 0.02f * a->sway, 28.f, 9.f, dt);
	a->hp.step(a->look_pitch * (1.f - 0.5f * bf) + nz(t * 0.45f, 4.f) * 0.015f * a->sway, 28.f, 9.f, dt);
	a->hr.step(a->look_roll + nz(t * 0.4f, 8.f) * 0.012f * a->sway, 28.f, 9.f, dt);
	a->by.step(a->look_yaw * bf, 20.f, 8.f, dt);
	a->bl.step(a->look_pitch * 0.5f * bf, 20.f, 8.f, dt);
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
	potion_update(a, dt);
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

	const float body_yaw = a->by.x;
	const float body_lean = a->bl.x;
	const float sq_y = 1.f + a->sq.x;
	const float sq_xz = 1.f / std::sqrt(std::max(0.5f, sq_y));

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
		gs_matrix_scale3f(sq_xz, sq_y, sq_xz);
		gs_matrix_translate3f(0.f, 12.f, 0.f);
		gs_matrix_rotaa4f(0.f, 1.f, 0.f, a->yaw_eff * kPi / 180.f);
		gs_matrix_rotaa4f(0.f, 0.f, 1.f, a->sway_roll);
		gs_matrix_translate3f(0.f, -12.f, 0.f);
	};
	auto upper_in = [&]() {
		gs_matrix_push();
		gs_matrix_translate3f(0.f, 12.f + br, 0.f);
		gs_matrix_rotaa4f(0.f, 1.f, 0.f, body_yaw);
		gs_matrix_rotaa4f(1.f, 0.f, 0.f, P.lean + body_lean);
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
	gs_eparam_t *fx_gtex_p = a->fx_effect ? gs_effect_get_param_by_name(a->fx_effect, "glint_tex") : nullptr;
	gs_eparam_t *fx_ghas_p = a->fx_effect ? gs_effect_get_param_by_name(a->fx_effect, "glint_has") : nullptr;
	gs_eparam_t *fx_gscale_p = a->fx_effect ? gs_effect_get_param_by_name(a->fx_effect, "glint_scale") : nullptr;
	gs_eparam_t *fx_gstr_p = a->fx_effect ? gs_effect_get_param_by_name(a->fx_effect, "glint_strength") : nullptr;
	gs_eparam_t *fx_goff_p = a->fx_effect ? gs_effect_get_param_by_name(a->fx_effect, "glint_off") : nullptr;
	bool glint_entity = false;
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
		gs_effect_set_float(fx_glint_p, foil ? 1.f : 0.f);
		gs_effect_set_float(fx_time_p, a->t);
		gs_texture_t *gt = glint_entity ? (a->glint_entity ? a->glint_entity : a->glint_item)
						: (a->glint_item ? a->glint_item : a->glint_entity);
		gs_effect_set_texture(fx_gtex_p, gt ? gt : tx);
		gs_effect_set_float(fx_ghas_p, (foil && gt) ? 1.f : 0.f);
		gs_effect_set_float(fx_gscale_p, glint_entity ? 0.16f : 8.f);
		gs_effect_set_float(fx_gstr_p, a->glint_strength);
		{
			const double ms = (double)a->t * 1000.0 * (double)a->glint_speed * 8.0;
			vec2 off;
			vec2_set(&off, -(float)(std::fmod(ms, 110000.0) / 110000.0), (float)(std::fmod(ms, 30000.0) / 30000.0));
			gs_effect_set_vec2(fx_goff_p, &off);
		}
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
		glint_entity = true;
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
		glint_entity = false;
		const float deg = kPi / 180.f;
		const float kHandX = 0.f;
		for (int slot = 0; slot < 2; ++slot) {
			const HeldItem &hi = a->held[slot];
			if (hi.mode == 0 || (hi.mode != 5 && !hi.tex)) continue;
			const bool left = slot == 1;
			const float sd = left ? -1.f : 1.f;
			const bool vanilla = a->held_style == 1;

			auto to_hand = [&]() {
				root_in();
				upper_in();
				gs_matrix_translate3f(-sd * (4.f + aw / 2.f), 24.f, 0.f);
				gs_matrix_rotaa4f(1.f, 0.f, 0.f, left ? larm : rarm);
				gs_matrix_rotaa4f(0.f, 0.f, 1.f, left ? P.alz - 0.03f : P.arz + 0.03f);
				gs_matrix_translate3f(0.f, -6.f, 0.f);
				gs_matrix_rotaa4f(1.f, 0.f, 0.f, left ? lelbow : relbow);
				gs_matrix_rotaa4f(0.f, 0.f, 1.f, left ? P.fzl : P.fzr);
			};
			auto vanilla_frame = [&]() {
				gs_matrix_rotaa4f(1.f, 0.f, 0.f, kPi);
				gs_matrix_translate3f(0.f, -4.f, 0.f);
				gs_matrix_rotaa4f(1.f, 0.f, 0.f, -kPi * 0.5f);
				gs_matrix_rotaa4f(0.f, 1.f, 0.f, kPi);
				gs_matrix_translate3f(sd * kHandX, 2.f, -10.f);
			};
			auto draw_buffer = [&]() {
				gs_vertbuffer_t *vb = gs_render_save();
				if (vb) {
					gs_load_vertexbuffer(vb);
					gs_draw(GS_TRIS, 0, 0);
					gs_vertexbuffer_destroy(vb);
				}
			};

			if (hi.mode == 5 && hi.is3D) {
				struct FaceRef { const ModelElement *el; std::string side; const ModelFace *face; gs_texture_t *tex; };
				std::vector<FaceRef> faces;
				for (const ModelElement &el : hi.elements) {
					for (const auto &fk : el.faces) {
						gs_texture_t *tx = (fk.second.texture == "#avatar_skin" || hi.useAvatarSkin)
							? a->skin_texture
							: model_texture(const_cast<HeldItem &>(hi), fk.second.texture, a->item_dir);
						if (tx) faces.push_back({&el, fk.first, &fk.second, tx});
					}
				}

				float rx = 75.f, ry = 45.f, rz = 0.f;
				float tx = 0.f, ty = 2.5f, tz = 0.f;
				float sx = 0.375f, sy = 0.375f, sz = 0.375f;
				auto dit = hi.display.end();
				if (left) dit = hi.display.find("thirdperson_lefthand");
				if (dit == hi.display.end()) dit = hi.display.find("thirdperson_righthand");
				if (dit != hi.display.end()) {
					const DisplayTransform &d = dit->second;
					rx = d.rotation[0]; ry = d.rotation[1]; rz = d.rotation[2];
					tx = d.translation[0]; ty = d.translation[1]; tz = d.translation[2];
					sx = d.scale[0]; sy = d.scale[1]; sz = d.scale[2];
				}
				if (hi.specialKind == "trident") {
					rx = 0.f; ry = -90.f; rz = 190.f;
					tx = 0.f; ty = 7.f; tz = 0.5f;
					sx = sy = sz = 0.75f;
					if (left) { ry = -ry; rz = -rz; tx = -tx; }
				}

				for (const FaceRef &fr : faces) {
					float cr = 1.f, cg = 1.f, cb = 1.f;
					if (fr.face->tinted && is_biome_green(hi.name)) {
						cr = 0.47f; cg = 0.74f; cb = 0.27f;
					}
					bind(fr.tex, a->foil[4 + slot], cr, cg, cb);
					const float tw = (float)gs_texture_get_width(fr.tex);
					const float th = (float)gs_texture_get_height(fr.tex);
					while (gs_effect_loop(cur_eff, "Draw")) {
						to_hand();
						vanilla_frame();
						gs_matrix_translate3f(sd * tx, ty, tz);
						gs_matrix_rotaa4f(1.f, 0.f, 0.f, rx * deg);
						gs_matrix_rotaa4f(0.f, 1.f, 0.f, sd * ry * deg);
						gs_matrix_rotaa4f(0.f, 0.f, 1.f, sd * rz * deg);
						gs_matrix_scale3f(sx, sy, sz);
						if (hi.hasItemTransform) {
							const DisplayTransform &it = hi.itemTransform;
							gs_matrix_translate3f(sd * it.translation[0] * 16.f, it.translation[1] * 16.f, it.translation[2] * 16.f);
							gs_matrix_rotaa4f(1.f, 0.f, 0.f, it.rotation[0] * deg);
							gs_matrix_rotaa4f(0.f, 1.f, 0.f, sd * it.rotation[1] * deg);
							gs_matrix_rotaa4f(0.f, 0.f, 1.f, sd * it.rotation[2] * deg);
							gs_matrix_scale3f(it.scale[0], it.scale[1], it.scale[2]);
						}
						gs_render_start(true);
						emit_model_face(*fr.el, fr.side, *fr.face, tw, th);
						draw_buffer();
						gs_matrix_pop();
						gs_matrix_pop();
					}
				}
				continue;
			}

			const int parts_n = hi.mode == 3 ? 3 : 1;
			for (int cp = 0; cp < parts_n; ++cp) {
				gs_texture_t *tx = cp == 1 ? hi.top : (cp == 2 ? hi.bottom : hi.tex);
				float r = hi.tint[0], g = hi.tint[1], b = hi.tint[2];
				if (hi.mode == 3 && cp == 1 && hi.tint_top) { r = 0.47f; g = 0.74f; b = 0.27f; }
				bind(tx, a->foil[4 + slot], r, g, b);
				if (light_on && cur_tint_p) {
					vec4 tc;
					vec4_set(&tc, cur_base[0] * 0.9f, cur_base[1] * 0.9f, cur_base[2] * 0.9f, 1.f);
					gs_effect_set_vec4(cur_tint_p, &tc);
				}
				HeldDisp dp = held_disp(hi.mode, hi.name);
				if (hi.mode == 1 || hi.mode == 2) {
					auto dit = hi.display.end();
					if (left) dit = hi.display.find("thirdperson_lefthand");
					if (dit == hi.display.end()) dit = hi.display.find("thirdperson_righthand");
					if (dit != hi.display.end()) {
						const DisplayTransform &d = dit->second;
						dp = HeldDisp{d.rotation[0], d.rotation[1], d.rotation[2],
							      d.translation[0], d.translation[1], d.translation[2], d.scale[0]};
					} else if (left) {
						dp.ry = -dp.ry;
						dp.rz = -dp.rz;
						dp.tx = -dp.tx;
					}
				}
				while (gs_effect_loop(cur_eff, "Draw")) {
					to_hand();
					if (vanilla || hi.mode == 4) {
						const float dptz = (hi.mode == 4 && left) ? 12.f : dp.tz;
						vanilla_frame();
						gs_matrix_translate3f(sd * dp.tx, dp.ty, dptz);
						gs_matrix_rotaa4f(1.f, 0.f, 0.f, dp.rx * deg);
						gs_matrix_rotaa4f(0.f, 1.f, 0.f, sd * dp.ry * deg);
						gs_matrix_rotaa4f(0.f, 0.f, 1.f, sd * dp.rz * deg);
						gs_matrix_scale3f(dp.s, dp.s, dp.s);
						gs_matrix_translate3f(-8.f, -8.f, -8.f);
					} else if (hi.mode == 3) {
						gs_matrix_translate3f(0.f, -3.f, 3.f);
					} else {
						gs_matrix_translate3f(0.f, -5.f, 1.f);
						if (hi.mode == 1) gs_matrix_rotaa4f(1.f, 0.f, 0.f, 0.9f);
					}
					gs_render_start(true);
					if (hi.mode == 4) emit_shield(hi);
					else if (hi.mode == 3) emit_item_cube(cp, vanilla);
					else if (hi.mode == 1) emit_item_voxels(hi, 13.6f, 0.2f, 0.8f, vanilla);
					else emit_item_voxels(hi, 8.8f, 0.5f, 0.7f, vanilla);
					draw_buffer();
					gs_matrix_pop();
					gs_matrix_pop();
				}
			}
		}
	};

	if (a->shadow_on && a->shadow_tex && a->fx_effect && !a->invisible) {
		const float lift_h = std::max(0.f, P.lift + std::clamp(a->bob.x, -1.5f, 3.f));
		const float hs = 1.f / (1.f + lift_h * 0.12f);
		const float sz = a->shadow_size * hs;
		const float al = std::clamp(a->shadow_strength, 0.f, 1.f) * 0.55f * hs;
		const float az = a->light_mode != 0 ? a->light_angle * kPi / 180.f : 0.f;
		vec4 sc, sf;
		vec4_set(&sc, 0.f, 0.f, 0.f, al);
		vec4_set(&sf, 0.f, 0.f, 0.f, 0.f);
		gs_effect_set_texture(fx_img, a->shadow_tex);
		gs_effect_set_vec4(fx_tint_p, &sc);
		gs_effect_set_vec4(fx_flash_p, &sf);
		gs_effect_set_float(fx_glint_p, 0.f);
		gs_enable_depth_test(false);
		gs_matrix_push();
		gs_matrix_translate3f(a->position_x * view_half_width(a) / 100.f + a->sway_x + std::sin(az) * 2.5f * sz,
				      a->position_y * view_half_height(a) / 100.f - 0.02f, 0.f);
		gs_matrix_rotaa4f(0.f, 1.f, 0.f, a->yaw_eff * kPi / 180.f);
		while (gs_effect_loop(a->fx_effect, "Draw")) textured_floor(7.f * sz, 5.f * sz, 0.f);
		gs_matrix_pop();
		gs_enable_depth_test(true);
		bind(a->skin_texture, false);
	}

	if (!a->invisible)
		while (gs_effect_loop(cur_eff, "Draw")) parts(0);

	gs_effect_t *solid = obs_get_base_effect(OBS_EFFECT_SOLID);
	gs_eparam_t *cp = gs_effect_get_param_by_name(solid, "color");
	vec4 tone, ecol, mcol, bcol, white;
	vec4_set(&tone, a->tone[0], a->tone[1], a->tone[2], 1.f);
	vec4_set(&white, 0.96f, 0.96f, 0.96f, 1.f);
	ecol = color_from(a->eye_color);
	mcol = color_from(a->mouth_color);
	bcol = color_from(a->blink_color);

	if (!a->invisible) while (gs_effect_loop(solid, "Solid")) {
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

		int pose_now = a->eff_pose;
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

		// Expressions are positioned from the eye boxes (face map or simple eyes) and
		// blend with the skin's own pixels instead of using fixed cells and colours.
		const int E = a->expression;
		const float faceTop = std::min(eb[0].r0, eb[1].r0);
		auto mixc = [](const vec4 &p, const vec4 &q, float k) {
			vec4 o;
			vec4_set(&o, p.x + (q.x - p.x) * k, p.y + (q.y - p.y) * k, p.z + (q.z - p.z) * k, 1.f);
			return o;
		};
		auto skin_at = [&](int r, int c) { return fcell(std::clamp(r, 0, 7), std::clamp(c, 0, 7)); };

		if (E == 1) {
			vec4 pink;
			vec4_set(&pink, 0.95f, 0.5f, 0.6f, 1.f);
			for (int s = 0; s < 2; s++) {
				const int rr = (int)eb[s].r1;
				if (rr > 7) continue;
				const int w = std::min(2, (int)(eb[s].c1 - eb[s].c0));
				const int cs = s == 0 ? (int)eb[s].c0 : (int)eb[s].c1 - w;
				for (int c = cs; c < cs + w; c++) cell(rr, c, mixc(skin_at(rr, c), pink, 0.55f));
			}
		}
		if (E == 3) {
			vec4 tl, td;
			vec4_set(&tl, 185.f / 255.f, 213.f / 255.f, 1.f, 1.f);
			vec4_set(&td, 77.f / 255.f, 148.f / 255.f, 232.f / 255.f, 1.f);
			const int nc = 1 + ((int)(t * 3.f) % 3);
			for (int s = 0; s < 2; s++) {
				const int col = s == 1 ? (int)eb[s].c1 - 1 : (int)eb[s].c0;
				const int r0 = (int)eb[s].r1;
				for (int i = 0; i < nc && r0 + i < 8; i++) cell(r0 + i, col, i == 0 ? tl : td);
			}
		}
		if (E == 6) {
			vec4 bag, dk;
			vec4_set(&bag, 0.42f, 0.30f, 0.5f, 1.f);
			vec4_set(&dk, 0.f, 0.f, 0.f, 1.f);
			for (int s = 0; s < 2; s++) {
				const Box &b = eb[s];
				const int rr = (int)b.r1;
				if (rr < 8)
					for (int c = (int)b.c0; c < (int)b.c1; c++) cell(rr, c, mixc(skin_at(rr, c), bag, 0.4f));
				if (!cl[s]) {
					const int lid = (int)((b.r1 - b.r0) * 0.5f);
					for (int r = (int)b.r0; r < (int)b.r0 + lid; r++)
						for (int c = (int)b.c0; c < (int)b.c1; c++)
							cell(r, c, mixc(skin_at(std::max(0, (int)b.r0 - 1), c), dk, 0.1f));
				}
			}
		}
		if (E == 9) {
			vec4 hc;
			vec4_set(&hc, 1.f, 0.3f, 0.45f, 1.f);
			static const char *heart[3] = {"X.X", "XXX", ".X."};
			for (int s = 0; s < 2; s++) {
				if (cl[s]) continue;
				const float ox = std::round((eb[s].c0 + eb[s].c1) * 0.5f) - 1.f;
				const float oy = std::round((eb[s].r0 + eb[s].r1) * 0.5f) - 1.f;
				for (int y = 0; y < 3; y++)
					for (int x = 0; x < 3; x++)
						if (heart[y][x] == 'X') rect(ox + x, oy + y, ox + x + 1.f, oy + y + 1.f, hc);
			}
		}
		if (E == 2) {
			vec4 sl, sd;
			vec4_set(&sl, 185.f / 255.f, 199.f / 255.f, 218.f / 255.f, 1.f);
			vec4_set(&sd, 77.f / 255.f, 148.f / 255.f, 232.f / 255.f, 1.f);
			const float col = eb[1].c1;
			const float rr = faceTop - 6.f + (float)((int)(t * 2.f) % 2);
			rect(col, rr, col + 1.f, rr + 1.f, sl);
			rect(col, rr + 1.f, col + 1.f, rr + 2.f, sd);
			rect(col, rr + 2.f, col + 1.f, rr + 3.f, sd);
		}
		if (E == 4) {
			vec4 red;
			if ((int)(t * 4.f) % 2) vec4_set(&red, 208.f / 255.f, 32.f / 255.f, 32.f / 255.f, 1.f);
			else vec4_set(&red, 1.f, 59.f / 255.f, 59.f / 255.f, 1.f);
			static const char *pat[5] = {"XX.XX", "X...X", ".....", "X...X", "XX.XX"};
			for (int y = 0; y < 5; y++)
				for (int x = 0; x < 5; x++)
					if (pat[y][x] == 'X')
						rect(eb[1].c1 + x, faceTop - 7.f + y, eb[1].c1 + x + 1.f, faceTop - 6.f + y, red);
		}
		if (E == 5) {
			vec4 gl, gd;
			vec4_set(&gl, 43.f / 255.f, 27.f / 255.f, 78.f / 255.f, 1.f);
			vec4_set(&gd, 59.f / 255.f, 42.f / 255.f, 102.f / 255.f, 1.f);
			rect(-1.f, faceTop - 5.f, 9.f, faceTop - 3.f, gl);
			const int tt2 = (int)(t * 2.f);
			const int start = (int)faceTop - 3;
			for (int c = 0; c < 8; c += 2) {
				const int len = std::min(1 + ((c * 7 + tt2) % 3), (int)faceTop - start);
				for (int i = 0; i < len; i++)
					rect((float)c, (float)(start + i), (float)(c + 1), (float)(start + i + 1), gd);
			}
		}

		// Brows only exist in the face map. Loud talking and Surprised lift them,
		// Anger lowers them.
		if (mapOn && (a->brow_up || E == 8 || E == 4)) {
			const bool up = a->brow_up || E == 8;
			const int dy = up ? -1 : 1;
			for (int r = 0; r < 8; r++)
				for (int c = 0; c < 8; c++)
					if (m[r][c] == 3 || m[r][c] == 4) cell(r, c, r > 0 ? fcell(r - 1, c) : tone);
			for (int r = 0; r < 8; r++)
				for (int c = 0; c < 8; c++)
					if (m[r][c] == 3 || m[r][c] == 4) {
						const int rr = r + dy;
						if (rr >= 0 && rr < 8) cell(rr, c, fcell(r, c));
					}
		}

		// Mouth: the map's mouth cells when it has them (and you have not forced the bar),
		// otherwise the simple bar. Both use blocky viseme shapes while talking:
		// 0 closed, 1 ah, 2 oh, 3 ee, 4 oo, 5 eh, 6 ss.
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
		int vis = a->visemes ? a->vis : 1;
		if (E == 8 && open < 0.12f) vis = 2;
		const bool shown = open > 0.1f || E == 8;
		auto snap = [](float v) { return std::round(v * 2.f) / 2.f; };
		if (a->mouth_on && shown) {
			if (useCells) {
				int mr0 = 99, mc0 = 99, mr1 = -1, mc1 = -1;
				for (int r = 0; r < 8; r++)
					for (int c = 0; c < 8; c++)
						if (m[r][c] == 5 || m[r][c] == 6) {
							mr0 = std::min(mr0, r); mr1 = std::max(mr1, r);
							mc0 = std::min(mc0, c); mc1 = std::max(mc1, c);
						}
				const float cw = (float)(mc1 - mc0 + 1), ch = (float)(mr1 - mr0 + 1);
				auto trim_of = [&](float frac) { return cw >= 3.f ? std::max(1, (int)std::floor(cw * frac)) : 0; };
				const int halfRow = mr0 + (int)std::ceil(ch * 0.5f) - 1;
				auto allowed = [&](int r, int c) {
					if (vis == 2) return c >= mc0 + trim_of(0.25f) && c <= mc1 - trim_of(0.25f);
					if (vis == 3) return r <= halfRow;
					if (vis == 4) return c >= mc0 + trim_of(0.3f) && c <= mc1 - trim_of(0.3f) && r <= halfRow;
					if (vis == 6) return r == mr0;
					return true;
				};
				vec4 tongue;
				vec4_set(&tongue, 0.7f, 0.25f, 0.3f, 1.f);
				for (int r = 0; r < 8; r++)
					for (int c = 0; c < 8; c++)
						if (m[r][c] == 5 && allowed(r, c)) cell(r, c, mcol);
				const bool tongueOk = vis == 0 || vis == 1 || vis == 2;
				if ((open > 0.55f || E == 8) && tongueOk)
					for (int r = 0; r < 8; r++)
						for (int c = 0; c < 8; c++)
							if (m[r][c] == 6 && allowed(r, c)) cell(r, c, tongue);
			} else {
				float mh = closed_h + std::max(open, E == 8 ? 0.6f : 0.f) * (a->mouth_h - closed_h);
				float bw = mw;
				switch (vis) {
				case 1: bw = mw * 0.75f; break;
				case 2: bw = mw * 0.4f; break;
				case 3: mh = closed_h + (mh - closed_h) * 0.45f; break;
				case 4: bw = mw * 0.25f; mh = closed_h + (mh - closed_h) * 0.6f; break;
				case 5: bw = mw * 0.9f; mh = closed_h + (mh - closed_h) * 0.65f; break;
				case 6: mh = closed_h; break;
				default: break;
				}
				bw = std::max(1.f, snap(bw));
				mh = std::max(closed_h, snap(mh));
				float mt, mb2;
				mouth_span(mh, mt, mb2);
				rect(4.f - bw * 0.5f, mt, 4.f + bw * 0.5f, mb2, mcol);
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

		gs_matrix_pop();
		gs_matrix_pop();
		gs_matrix_pop();
	}

	/* Minecraft-style cape: a 10x16x1 cuboid with the standard 64x32
	 * cape atlas.  The rear panel uses (1,1)-(11,17), the lining uses
	 * (12,1)-(22,17), and the narrow strips wrap the four edges. */
	if (a->cape_enabled && a->cape_texture && !a->invisible) {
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
	if (a->show_outer_layer && !a->invisible) {
		bind(a->skin_texture, false);
		while (gs_effect_loop(cur_eff, "Draw")) {
			if (modern) {
				parts(1);
			} else {
				// Legacy 64x32 skins only contain the hat/ head overlay.
				root_in();
				upper_in();
				head_in();
				box(32, 0, 8, 8, 8, 0, 4, 0, 0.5f, false, true, 0, -1, true);
				gs_matrix_pop();
				gs_matrix_pop();
				gs_matrix_pop();
			}
		}
	}

	for (int slot = 0; slot < 4; ++slot)
		if (a->armor_tex[slot]) armor_draw(slot);

	// Held items continue with the normal OBS depth state.
	held_draw();

	auto potion_draw = [&]() {
		if (a->potion_p.empty() || a->potion_tex.empty() || !a->fx_effect) return;
		const float yaw = a->yaw_eff * kPi / 180.f;
		const float cs = std::cos(yaw), sn = std::sin(yaw);
		const float ox = a->position_x * view_half_width(a) / 100.f + a->sway_x;
		const float oy = a->position_y * view_half_height(a) / 100.f + body_y;
		struct PItem { float x, y, z; const Particle *p; };
		std::vector<PItem> items;
		items.reserve(a->potion_p.size());
		for (const Particle &p : a->potion_p) {
			const float lx = p.x * sq_xz, lz = p.z * sq_xz;
			items.push_back({ox + lx * cs + lz * sn, oy + p.y * sq_y, -lx * sn + lz * cs, &p});
		}
		std::sort(items.begin(), items.end(), [](const PItem &l, const PItem &r) { return l.z < r.z; });
		reset_fx_params();
		const float alpha = a->potion_faint ? 0.15f : 1.f;
		const size_t frames = a->potion_tex.size();
		while (gs_effect_loop(a->fx_effect, "Draw")) {
			for (const PItem &it : items) {
				const Particle &p = *it.p;
				const float age = 1.f - p.life / p.maxlife;
				const size_t fi = std::min(frames - 1, (size_t)(std::clamp(age, 0.f, 0.999f) * (float)frames));
				gs_texture_t *tex = a->potion_tex[fi];
				if (!tex) continue;
				vec4 tc;
				vec4_set(&tc, a->potion_rgb[0] * p.seed, a->potion_rgb[1] * p.seed, a->potion_rgb[2] * p.seed, alpha);
				gs_effect_set_texture(fx_img, tex);
				gs_effect_set_vec4(fx_tint_p, &tc);
				gs_effect_update_params(a->fx_effect);
				const float w = 2.6f * p.size;
				gs_matrix_push();
				gs_matrix_translate3f(it.x, it.y, it.z);
				gs_matrix_rotaa4f(1.f, 0.f, 0.f, -a->cam_pitch * kPi / 180.f);
				textured_quad(0.f, 0.f, 0.f, w, w, 0.f);
				gs_matrix_pop();
			}
		}
	};
	potion_draw();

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
#include <QLineEdit>
#include <QMouseEvent>
#include <QPainter>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QSlider>
#include <QStackedWidget>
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
		f.setPointSize(8);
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
	static constexpr int kCell = 24;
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

	QSize sizeHint() const override { return QSize(240, 520); }
	QSize minimumSizeHint() const override { return QSize(170, 160); }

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

private:
	enum BindKind { BindBool, BindCombo, BindSlider, BindIntSlider, BindText };
	struct Binding {
		QString key;
		BindKind kind;
		QWidget *w;
		double scale;
		QLabel *label;
		QString text;
		int decimals;
	};

	QString       m_currentSource;
	QComboBox    *m_sourceCombo   = nullptr;
	QComboBox    *m_pageCombo     = nullptr;
	QStackedWidget *m_stack       = nullptr;
	QPushButton  *m_refreshButton = nullptr;
	FaceGridWidget *m_grid        = nullptr;
	QPushButton  *m_partBtn[8]    = {};
	QPushButton  *m_eraserBtn     = nullptr;
	QLabel       *m_help          = nullptr;
	QCheckBox    *m_useMap        = nullptr;
	QCheckBox    *m_mirror        = nullptr;
	QStringList   m_lines;
	int           m_part          = 1;
	QPushButton  *m_eyeColorBtn   = nullptr;
	QPushButton  *m_blinkColorBtn = nullptr;
	QPushButton  *m_mouthColorBtn = nullptr;
	QColor        m_eyeColor   = QColor(0x18, 0x18, 0x18);
	QColor        m_blinkColor = QColor(0x18, 0x18, 0x18);
	QColor        m_mouthColor = QColor(0x10, 0x10, 0x28);
	bool          m_loading   = false;
	std::vector<Binding> m_binds;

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

	QCheckBox *AddCheck(QVBoxLayout *l, const QString &text, const char *key, const QString &tip = QString())
	{
		auto *cb = new QCheckBox(text, this);
		if (!tip.isEmpty()) cb->setToolTip(tip);
		l->addWidget(cb);
		m_binds.push_back({QString::fromLatin1(key), BindBool, cb, 1.0, nullptr, QString(), 0});
		const QByteArray k = key;
		connect(cb, &QCheckBox::toggled, this, [this, k](bool on) { if (!m_loading) ApplyBool(k.constData(), on); });
		return cb;
	}

	QComboBox *AddCombo(QVBoxLayout *l, const QString &label, const char *key, const QStringList &items)
	{
		l->addWidget(new QLabel(label, this));
		auto *cb = new QComboBox(this);
		cb->addItems(items);
		cb->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
		cb->setMinimumContentsLength(6);
		l->addWidget(cb);
		m_binds.push_back({QString::fromLatin1(key), BindCombo, cb, 1.0, nullptr, QString(), 0});
		const QByteArray k = key;
		connect(cb, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
			[this, k](int i) { if (!m_loading) ApplyInt(k.constData(), i); });
		return cb;
	}

	QSlider *AddSlider(QVBoxLayout *l, const QString &label, const char *key, double lo, double hi, double step,
			   int decimals = 2, bool isInt = false)
	{
		auto *lab = new QLabel(label, this);
		auto *sl = new QSlider(Qt::Horizontal, this);
		const double scale = isInt ? 1.0 : 1.0 / step;
		sl->setRange((int)std::lround(lo * scale), (int)std::lround(hi * scale));
		l->addWidget(lab);
		l->addWidget(sl);
		const QByteArray k = key;
		m_binds.push_back({QString::fromLatin1(key), isInt ? BindIntSlider : BindSlider, sl, scale, lab, label,
				   isInt ? 0 : decimals});
		connect(sl, &QSlider::valueChanged, this, [this, lab, label, scale, decimals, isInt, k](int v) {
			const double val = (double)v / scale;
			lab->setText(QStringLiteral("%1: %2").arg(label).arg(val, 0, 'f', isInt ? 0 : decimals));
			if (m_loading) return;
			if (isInt) ApplyInt(k.constData(), v);
			else ApplyDouble(k.constData(), val);
		});
		return sl;
	}

	QLineEdit *AddText(QVBoxLayout *l, const QString &label, const char *key, const QString &placeholder)
	{
		l->addWidget(new QLabel(label, this));
		auto *le = new QLineEdit(this);
		le->setPlaceholderText(placeholder);
		l->addWidget(le);
		m_binds.push_back({QString::fromLatin1(key), BindText, le, 1.0, nullptr, QString(), 0});
		const QByteArray k = key;
		connect(le, &QLineEdit::editingFinished, this, [this, k, le]() {
			if (!m_loading) ApplyString(k.constData(), le->text());
		});
		return le;
	}

	void LoadBindings(obs_data_t *s)
	{
		for (const Binding &b : m_binds) {
			const QByteArray k = b.key.toUtf8();
			QSignalBlocker blk(b.w);
			switch (b.kind) {
			case BindBool:
				static_cast<QCheckBox *>(b.w)->setChecked(obs_data_get_bool(s, k.constData()));
				break;
			case BindCombo:
				static_cast<QComboBox *>(b.w)->setCurrentIndex((int)obs_data_get_int(s, k.constData()));
				break;
			case BindText:
				static_cast<QLineEdit *>(b.w)->setText(QString::fromUtf8(obs_data_get_string(s, k.constData())));
				break;
			case BindSlider: {
				const double v = obs_data_get_double(s, k.constData());
				static_cast<QSlider *>(b.w)->setValue((int)std::lround(v * b.scale));
				b.label->setText(QStringLiteral("%1: %2").arg(b.text).arg(v, 0, 'f', b.decimals));
				break;
			}
			case BindIntSlider: {
				const int v = (int)obs_data_get_int(s, k.constData());
				static_cast<QSlider *>(b.w)->setValue(v);
				b.label->setText(QStringLiteral("%1: %2").arg(b.text).arg(v));
				break;
			}
			}
		}
	}

	void BuildUi()
	{
		auto *outer = new QVBoxLayout(this);
		outer->setContentsMargins(0, 0, 0, 0);
		auto *scroll = new QScrollArea(this);
		scroll->setWidgetResizable(true);
		scroll->setFrameShape(QFrame::NoFrame);
		scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
		auto *content = new QWidget(scroll);
		scroll->setWidget(content);
		outer->addWidget(scroll);
		auto *root = new QVBoxLayout(content);
		root->setContentsMargins(6, 6, 6, 6);
		root->setSpacing(6);

		auto *srcRow = new QHBoxLayout();
		m_sourceCombo = new QComboBox(this);
		m_sourceCombo->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
		m_sourceCombo->setMinimumContentsLength(6);
		m_sourceCombo->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
		srcRow->addWidget(m_sourceCombo, 1);
		m_refreshButton = new QPushButton(tr("\u27F3"), this);
		m_refreshButton->setFixedWidth(26);
		m_refreshButton->setToolTip(tr("Refresh the source list and reload the skin preview"));
		srcRow->addWidget(m_refreshButton);
		root->addLayout(srcRow);
		connect(m_sourceCombo, QOverload<int>::of(&QComboBox::currentIndexChanged),
			this, &SkinAvatarDock::OnSourceChanged);
		connect(m_refreshButton, &QPushButton::clicked, this, &SkinAvatarDock::RefreshSourceList);

		m_pageCombo = new QComboBox(this);
		m_pageCombo->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
		m_pageCombo->setMinimumContentsLength(6);
		m_stack = new QStackedWidget(this);
		root->addWidget(m_pageCombo);
		root->addWidget(m_stack);

		auto page = [&](const QString &name) -> QVBoxLayout * {
			auto *w = new QWidget(m_stack);
			auto *lay = new QVBoxLayout(w);
			lay->setContentsMargins(0, 0, 0, 0);
			lay->setSpacing(3);
			m_stack->addWidget(w);
			m_pageCombo->addItem(name);
			return lay;
		};

		auto *fl = page(tr("Face"));
		m_useMap = new QCheckBox(tr("Use face map"), this);
		m_useMap->setToolTip(tr("Simple eyes and mouth fill in anything the map leaves empty"));
		fl->addWidget(m_useMap);
		connect(m_useMap, &QCheckBox::toggled, this, [this](bool on) {
			if (!m_loading) ApplyInt("face_mode", on ? 1 : 0);
		});
		static const char *const shortNames[8] = {"R eye", "L eye", "R brow", "L brow", "Mouth", "Wide", "R pupil", "L pupil"};
		auto *partGrid = new QGridLayout();
		partGrid->setSpacing(3);
		for (int i = 0; i < 8; ++i) {
			auto *btn = new QPushButton(QStringLiteral("%1 %2").arg(i + 1).arg(tr(shortNames[i])), this);
			btn->setCheckable(true);
			btn->setCursor(Qt::PointingHandCursor);
			btn->setToolTip(tr(kPartHelp[i]));
			partGrid->addWidget(btn, i / 2, i % 2);
			m_partBtn[i] = btn;
			connect(btn, &QPushButton::clicked, this, [this, i]() { SetPart(i + 1); });
		}
		m_eraserBtn = new QPushButton(tr("Eraser"), this);
		m_eraserBtn->setCheckable(true);
		partGrid->addWidget(m_eraserBtn, 4, 0, 1, 2);
		connect(m_eraserBtn, &QPushButton::clicked, this, [this]() { SetPart(0); });
		fl->addLayout(partGrid);

		m_help = new QLabel(this);
		m_help->setWordWrap(true);
		m_help->setStyleSheet(QStringLiteral("color:#9aa; font-size:10px;"));
		fl->addWidget(m_help);

		m_grid = new FaceGridWidget(this);
		m_grid->onPaint = [this](int r, int c, bool erase) { PaintCell(r, c, erase); };
		fl->addWidget(m_grid, 0, Qt::AlignHCenter);
		auto *hint = new QLabel(tr("Drag to paint, right-click erases"), this);
		hint->setStyleSheet(QStringLiteral("color:#9aa; font-size:10px;"));
		hint->setWordWrap(true);
		fl->addWidget(hint);

		m_mirror = new QCheckBox(tr("Mirror to other side"), this);
		m_mirror->setChecked(true);
		fl->addWidget(m_mirror);
		AddCheck(fl, tr("Show map on avatar"), "guides");

		auto *toolRow = new QHBoxLayout();
		auto *clearBtn = new QPushButton(tr("Clear"), this);
		auto *resetBtn = new QPushButton(tr("Reset"), this);
		toolRow->addWidget(clearBtn);
		toolRow->addWidget(resetBtn);
		fl->addLayout(toolRow);
		connect(clearBtn, &QPushButton::clicked, this, &SkinAvatarDock::OnClearFace);
		connect(resetBtn, &QPushButton::clicked, this, &SkinAvatarDock::OnResetFace);

		AddCombo(fl, tr("Eye style"), "eye_type",
			 {tr("Skin default"), tr("Dots"), tr("Wide"), tr("Happy"), tr("Sleepy"), tr("X"), tr("Line")});
		AddSlider(fl, tr("Eye row"), "eye_row", 2, 6, 1, 0, true);
		AddSlider(fl, tr("Eye inset"), "eye_inset", 0, 3, 1, 0, true);
		AddSlider(fl, tr("Eye width"), "eye_w", 1, 3, 1, 0, true);
		AddSlider(fl, tr("Eye height"), "eye_h", 1, 3, 1, 0, true);

		auto *colRow = new QHBoxLayout();
		m_eyeColorBtn = new QPushButton(tr("Eye"), this);
		m_blinkColorBtn = new QPushButton(tr("Blink"), this);
		m_mouthColorBtn = new QPushButton(tr("Mouth"), this);
		colRow->addWidget(m_eyeColorBtn);
		colRow->addWidget(m_blinkColorBtn);
		colRow->addWidget(m_mouthColorBtn);
		fl->addLayout(colRow);
		connect(m_eyeColorBtn,   &QPushButton::clicked, this, &SkinAvatarDock::OnEyeColorClicked);
		connect(m_blinkColorBtn, &QPushButton::clicked, this, &SkinAvatarDock::OnBlinkColorClicked);
		connect(m_mouthColorBtn, &QPushButton::clicked, this, &SkinAvatarDock::OnMouthColorClicked);

		auto *xl = page(tr("Expression and mouth"));
		AddCombo(xl, tr("Expression"), "expression",
			 {tr("None"), tr("Blush"), tr("Sweat drop"), tr("Tears"), tr("Anger mark"), tr("Gloom"),
			  tr("Tired"), tr("Wink"), tr("Surprised"), tr("Hearts")});
		AddCheck(xl, tr("Open mouth when talking"), "mouth_on");
		AddCheck(xl, tr("Block mouth shapes"), "mouth_visemes",
			 tr("ah / oh / oo / ee / eh / ss picked from your voice"));
		AddCheck(xl, tr("Auto mouth range"), "auto_range",
			 tr("Adapts mouth size to how loud you are, so it uses its full range"));
		AddSlider(xl, tr("Open (ah/eh) above openness"), "vis_f1", 0.1, 0.9, 0.05);
		AddSlider(xl, tr("Front (ee/eh) above frontness"), "vis_front", 0.3, 0.95, 0.05);
		AddSlider(xl, tr("Back (oh/oo) below frontness"), "vis_back", 0.05, 0.7, 0.05);
		AddSlider(xl, tr("Hiss (ss) above hissiness"), "vis_hiss", 0.05, 0.9, 0.05);
		AddCheck(xl, tr("Log detection to OBS log"), "vis_debug");
		AddSlider(xl, tr("Soft shapes below loudness"), "vis_soft", 0.1, 0.8, 0.05);
		AddSlider(xl, tr("Shape hold (ms)"), "vis_hold_ms", 20.0, 200.0, 5.0, 0);
		AddCombo(xl, tr("Mouth style"), "mouth_style", {tr("Automatic"), tr("Bar"), tr("Face map")});
		AddSlider(xl, tr("Bar width"), "mouth_w", 1.0, 6.0, 0.5, 1);
		AddSlider(xl, tr("Bar row"), "mouth_row", 4, 7, 1, 0, true);
		AddSlider(xl, tr("Bar max height"), "mouth_h", 1.0, 3.0, 0.25);
		AddCheck(xl, tr("Auto blink"), "blink_on");
		AddSlider(xl, tr("Blink min (s)"), "blink_min", 0.5, 10.0, 0.1, 1);
		AddSlider(xl, tr("Blink max (s)"), "blink_max", 1.0, 15.0, 0.1, 1);
		AddSlider(xl, tr("Blink length (ms)"), "blink_ms", 40.0, 500.0, 5.0, 0);
		AddSlider(xl, tr("Double blink (%)"), "double_chance", 0.0, 100.0, 1.0, 0);

		auto *ml = page(tr("Motion"));
		AddCombo(ml, tr("Pose"), "pose",
			 {tr("Standing"), tr("Sitting"), tr("Wave"), tr("Cheer"), tr("Shrug"), tr("Hands on hips"),
			  tr("Arms crossed"), tr("Thinking"), tr("Dozing"), tr("Lean forward"), tr("Hop"), tr("Float"),
			  tr("Walk"), tr("Run"), tr("Stretch")});
		AddCheck(ml, tr("Sitting (overrides pose)"), "sitting");
		AddCheck(ml, tr("Idle behaviors when quiet"), "idle_on");
		AddSlider(ml, tr("Quiet time before idle (s)"), "idle_delay", 2.0, 60.0, 0.5, 1);
		AddSlider(ml, tr("Head sway"), "sway", 0.0, 3.0, 0.05);
		AddSlider(ml, tr("Talk reaction"), "bounce", 0.0, 3.0, 0.05);
		AddSlider(ml, tr("Squash and stretch"), "squash", 0.0, 2.0, 0.05);
		AddCheck(ml, tr("Head follows cursor"), "cursor_follow");
		AddCombo(ml, tr("Screen to follow"), "cursor_mode", {tr("Monitor under cursor"), tr("All monitors"), tr("Primary only")});
		AddSlider(ml, tr("Turn strength"), "cursor_strength", 0.1, 2.0, 0.05);
		AddSlider(ml, tr("Torso follows head"), "body_follow", 0.0, 1.0, 0.05);
		AddCheck(ml, tr("Pupils follow cursor"), "cursor_eyes");
		AddCheck(ml, tr("Mirror left/right"), "cursor_invert");

		auto *vl = page(tr("View and skin"));
		AddCombo(vl, tr("View"), "view_preset", {tr("Custom"), tr("Front"), tr("Three-quarter"), tr("Side"), tr("Back")});
		AddSlider(vl, tr("Turn"), "cam_yaw", -90.0, 90.0, 1.0, 0);
		AddSlider(vl, tr("Tilt"), "cam_pitch", -30.0, 60.0, 1.0, 0);
		AddSlider(vl, tr("Zoom"), "cam_zoom", 0.3, 4.0, 0.05);
		AddSlider(vl, tr("Position X"), "position_x", -100.0, 100.0, 1.0, 0);
		AddSlider(vl, tr("Position Y"), "position_y", -100.0, 100.0, 1.0, 0);
		AddCombo(vl, tr("Arm width"), "arm_mode", {tr("Auto-detect"), tr("Wide (Steve)"), tr("Slim (Alex)")});
		AddCheck(vl, tr("Outer skin layer"), "show_outer_layer");
		AddCheck(vl, tr("3D skin layers"), "skin_layers");
		AddSlider(vl, tr("3D pixel depth"), "layer_depth", 0.05, 0.8, 0.01);
		AddCheck(vl, tr("Cape"), "cape_enabled");
		AddSlider(vl, tr("Cape movement"), "cape_strength", 0.0, 2.5, 0.05);

		auto *ll = page(tr("Light, shadow, glint"));
		AddCombo(ll, tr("Lighting"), "light_mode", {tr("Off"), tr("Minecraft (soft)"), tr("Dramatic")});
		AddSlider(ll, tr("Strength"), "light_strength", 0.0, 1.0, 0.05);
		AddSlider(ll, tr("Light direction"), "light_angle", -90.0, 90.0, 1.0, 0);
		AddCheck(ll, tr("Ground shadow"), "shadow_on");
		AddSlider(ll, tr("Shadow strength"), "shadow_strength", 0.0, 1.0, 0.05);
		AddSlider(ll, tr("Shadow size"), "shadow_size", 0.5, 2.0, 0.05);
		AddSlider(ll, tr("Glint strength"), "glint_strength", 0.0, 1.0, 0.05);
		AddSlider(ll, tr("Glint speed"), "glint_speed", 0.0, 1.0, 0.05);

		auto *el = page(tr("Particles"));
		AddCombo(el, tr("Effect"), "fx_type",
			 {tr("None"), tr("Rain"), tr("Snow"), tr("Sakura petals"), tr("Autumn leaves"), tr("Embers"),
			  tr("Fireflies"), tr("Bubbles"), tr("Confetti"), tr("Hearts"), tr("Sparkles"), tr("Enchanting glyphs")});
		AddSlider(el, tr("Amount"), "fx_density", 0.1, 2.5, 0.05);
		AddSlider(el, tr("Speed"), "fx_speed", 0.2, 3.0, 0.05);
		AddSlider(el, tr("Size"), "fx_size", 0.4, 3.0, 0.05);
		AddSlider(el, tr("Wind"), "fx_wind", -2.0, 2.0, 0.05);

		auto *pl = page(tr("Potion effects"));
		AddCheck(pl, tr("Emit potion particles"), "potion_fx");
		AddCheck(pl, tr("Invisible"), "invisible",
			 tr("Hides the player, cape, face and shadow but keeps armor, held items and particles. Also turns on when 'invisibility' is in the effects list."));
		auto *potionText = AddText(pl, tr("Effects (names or #hex)"), "potion_effects", tr("speed, regeneration, #ff8800"));
		pl->addWidget(new QLabel(tr("Quick add"), this));
		auto *addCombo = new QComboBox(this);
		addCombo->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
		addCombo->setMinimumContentsLength(6);
		addCombo->addItem(tr("Choose an effect..."));
		for (int i = 0; i < kPotionDefCount; ++i) addCombo->addItem(QString::fromLatin1(kPotionDefs[i].id));
		pl->addWidget(addCombo);
		connect(addCombo, QOverload<int>::of(&QComboBox::activated), this, [this, potionText, addCombo](int i) {
			if (i <= 0) return;
			QString cur = potionText->text().trimmed();
			if (!cur.isEmpty() && !cur.endsWith(QLatin1Char(','))) cur += QStringLiteral(", ");
			cur += addCombo->itemText(i);
			potionText->setText(cur);
			ApplyString("potion_effects", cur);
			addCombo->setCurrentIndex(0);
		});
		auto *clearFx = new QPushButton(tr("Clear effects"), this);
		pl->addWidget(clearFx);
		connect(clearFx, &QPushButton::clicked, this, [this, potionText]() {
			potionText->clear();
			ApplyString("potion_effects", QString());
		});
		AddSlider(pl, tr("Amount"), "potion_density", 0.2, 3.0, 0.05);
		AddCheck(pl, tr("Faint (beacon style)"), "potion_faint");
		auto *potionNote = new QLabel(tr("With the Minecraft link on, effects from the game are added automatically."), this);
		potionNote->setWordWrap(true);
		potionNote->setStyleSheet(QStringLiteral("color:#9aa; font-size:10px;"));
		pl->addWidget(potionNote);

		auto fit = [this](int idx) {
			for (int i = 0; i < m_stack->count(); ++i) {
				const QSizePolicy::Policy pol = i == idx ? QSizePolicy::Preferred : QSizePolicy::Ignored;
				m_stack->widget(i)->setSizePolicy(pol, pol);
			}
			m_stack->setCurrentIndex(idx);
			m_stack->adjustSize();
			m_stack->updateGeometry();
		};
		connect(m_pageCombo, QOverload<int>::of(&QComboBox::currentIndexChanged), this, fit);
		fit(0);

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
				? QStringLiteral("QPushButton { background:%1; color:%2; border:2px solid #ffffff; padding:2px; font-weight:bold; }")
					.arg(col.name(), fg)
				: QStringLiteral("QPushButton { background:%1; color:#ffffff; border:1px solid %2; padding:2px; }")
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
		bool useMap = false;
		m_loading = true;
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
					LoadBindings(s);
					obs_data_release(s);
				}
				obs_source_release(src);
			}
		}
		m_useMap->setChecked(useMap);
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

	void ApplyDouble(const char *key, double value)
	{
		if (m_currentSource.isEmpty() || m_loading) return;
		obs_source_t *src = obs_get_source_by_name(m_currentSource.toUtf8().constData());
		if (!src) return;
		obs_data_t *s = obs_source_get_settings(src);
		if (s) { obs_data_set_double(s, key, value); obs_source_update(src, s); obs_data_release(s); }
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
	static const char *const kWanted[] = {
		"item/", "block/", "entity/equipment/", "entity/shield",
		"entity/chest/", "entity/skeleton/", "entity/wither_skeleton/",
		"entity/zombie/", "entity/creeper/", "entity/piglin/",
		"entity/enderdragon/", "entity/trident", "entity/bed/",
		"models/armor/", "particle/", "misc/enchanted_glint"
	};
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
			rel = name.mid((int)std::strlen(kTextureRoot));
			for (const char *w : kWanted) if (rel.startsWith(QLatin1String(w))) wanted = true;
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

	void Apply(const QString &sig, const int mats[4], const QString &hand, const QString &off, const QString &foil, const QString &potion)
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
			obs_data_set_string(s, "potion_link", potion.toUtf8().constData());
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
			Apply(QStringLiteral("off"), none, QString(), QString(), QStringLiteral("000000"), QString());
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
		QStringList effect_names;
		const QJsonValue ev = o.value(QStringLiteral("effects"));
		if (ev.isArray()) {
			for (const QJsonValue &e : ev.toArray()) {
				QString nm = e.isString() ? e.toString() : e.toObject().value(QStringLiteral("id")).toString();
				if (nm.isEmpty() && e.isObject()) nm = e.toObject().value(QStringLiteral("name")).toString();
				nm = CleanItem(nm.section(QLatin1Char(':'), -1).section(QLatin1Char('.'), -1));
				if (!nm.isEmpty()) effect_names.append(nm);
			}
		}
		const QString potion = effect_names.join(QLatin1Char(','));
		const QString sig = QStringLiteral("%1,%2,%3,%4,%5,%6,%7,%8").arg(mats[0]).arg(mats[1]).arg(mats[2]).arg(mats[3]).arg(hand, off, foil).arg(potion);
		Apply(sig, mats, hand, off, foil, potion);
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
