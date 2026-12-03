		};

		bool closed = a->blink_left > 0.f;
		float ey = (float)a->eye_row;
		for (int side = 0; side < 2; side++) {
			float ex = side == 0 ? (float)a->eye_inset : 8.f - a->eye_inset - 2.f;
			if (a->eye_type != 0 || closed)
				rect(ex, ey, ex + 2.f, ey + 2.f, tone);
			if (closed) {
				rect(ex, ey + 1.f, ex + 2.f, ey + 1.5f, ecol);
				continue;
			}
			switch (a->eye_type) {
			case 1:
				rect(ex + 0.5f, ey, ex + 1.5f, ey + 2.f, ecol);
				break;
			case 2:
				rect(ex, ey, ex + 2.f, ey + 2.f, white);
				rect(ex + 0.5f, ey + 0.5f, ex + 1.5f, ey + 1.5f, ecol);
				break;
			case 3:
				rect(ex, ey + 0.5f, ex + 2.f, ey + 1.f, ecol);
				rect(ex, ey + 1.f, ex + 0.5f, ey + 1.5f, ecol);
				rect(ex + 1.5f, ey + 1.f, ex + 2.f, ey + 1.5f, ecol);
				break;
			case 4:
				rect(ex, ey + 1.f, ex + 2.f, ey + 2.f, white);
				rect(ex + 0.5f, ey + 1.f, ex + 1.5f, ey + 2.f, ecol);
				rect(ex, ey + 0.75f, ex + 2.f, ey + 1.f, ecol);
				break;
			case 5:
				rect(ex, ey, ex + 0.5f, ey + 0.5f, ecol);
				rect(ex + 1.5f, ey, ex + 2.f, ey + 0.5f, ecol);
				rect(ex + 0.75f, ey + 0.75f, ex + 1.25f, ey + 1.25f, ecol);
				rect(ex, ey + 1.5f, ex + 0.5f, ey + 2.f, ecol);
				rect(ex + 1.5f, ey + 1.5f, ex + 2.f, ey + 2.f, ecol);
				break;
			case 6:
				rect(ex, ey + 1.f, ex + 2.f, ey + 1.5f, ecol);
				break;
			default:
				break;
			}
		}

		if (a->mouth_on) {
			// Keep a small closed-mouth line visible while idle. Audio only
			// controls how far the mouth opens; it no longer controls whether
			// the mouth exists at all.
			float w = a->mouth_w;
			float x0 = 4.f - w / 2.f;
			float r0 = (float)a->mouth_row;
			float open_amount = std::clamp(open, 0.f, 1.f);
			float thickness = 0.45f + open_amount * 1.55f;
			float r1 = std::min(r0 + thickness, 8.f);
			rect(x0, r0, x0 + w, r1, mcol);
		}
		gs_matrix_pop();
	}
	gs_enable_depth_test(true);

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
