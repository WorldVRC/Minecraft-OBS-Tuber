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
 *  Module entry
 * =========================================================================== */
bool obs_module_load(void)
{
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
	if (g_cursor_timer) {
		g_cursor_timer->stop();
		g_cursor_timer = nullptr;
	}
	obs_frontend_remove_dock("skin_avatar_dock");
}
