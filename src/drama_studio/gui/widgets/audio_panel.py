"""Shared A/B transport with a separate loudness and leveling inspector."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import QEventLoop, Qt, QTimer, QUrl, Signal
from PySide6.QtMultimedia import (
    QAudioFormat,
    QAudioOutput,
    QAudioSink,
    QMediaDevices,
    QMediaPlayer,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QPushButton,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionSlider,
    QVBoxLayout,
    QWidget,
)
import soundfile as sf

from drama_studio.gui.widgets.glass_card import KpiCard
from drama_studio.gui.widgets.studio_controls import button, label, rule, set_icon
from drama_studio.gui.widgets.studio_monitor import StudioMonitor
from drama_studio.gui.widgets.themed_controls import AnimatedSegmentTrack
from drama_studio.models import AudioAnalysisReport, AudioLevelingConfig


def _fmt_ms(ms: int) -> str:
    minutes, rest = divmod(max(0, int(ms)), 60000)
    return f"{minutes:02d}:{rest // 1000:02d}.{rest % 1000:03d}"


class _SeekSlider(QSlider):
    """Jump directly to the pointer on press, while keeping native keyboard controls."""

    _fine_origin: tuple[float, int] | None = None

    def _move_to(self, event) -> None:
        if self._fine_origin is not None:
            x, start = self._fine_origin
            self.setSliderPosition(start + round(event.position().x() - x))
            event.accept()
            return
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        bounds = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, self
        )
        span = max(1, self.width() - bounds.width())
        x = round(event.position().x() - bounds.width() / 2)
        self.setSliderPosition(QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), x, span, option.upsideDown
        ))
        event.accept()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._fine_origin = ((event.position().x(), self.value())
                                 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else None)
            self.setSliderDown(True)
            self._move_to(event)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self.isSliderDown():
            self._move_to(event)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self.isSliderDown() and event.button() == Qt.MouseButton.LeftButton:
            self._move_to(event)
            self.setSliderDown(False)
            self._fine_origin = None
        else:
            super().mouseReleaseEvent(event)


class _PcmScrubber:
    """Low-latency audio grain scrubber via QtMultimedia push QAudioSink (header-only cache, no WASAPI lock)."""

    def __init__(self, parent: QWidget) -> None:
        self._parent = parent
        self._pcm_cache: dict[str, tuple[int, int, int]] = {}  # path -> (sr, channels, frames)
        self._active_path: str = ""
        self._sink: QAudioSink | None = None
        self._io = None
        self._sink_fmt: QAudioFormat | None = None
        self._last_scrub_ts: float = 0.0
        self._last_ms: int = -1000
        self._idle_timer = QTimer(parent)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.setInterval(180)
        self._idle_timer.timeout.connect(self.stop)

    def load_file(self, path: str) -> None:
        self._active_path = path
        if not path or path in self._pcm_cache or not Path(path).is_file():
            return
        try:
            info = sf.info(path)
            self._pcm_cache[path] = (int(info.samplerate), int(info.channels), int(info.frames))
        except Exception:
            pass

    def invalidate_cache(self) -> None:
        self._idle_timer.stop()
        self.stop()
        self._pcm_cache.clear()
        self._active_path = ""

    def stop(self) -> None:
        self._idle_timer.stop()
        self._io = None
        if self._sink is not None:
            try:
                self._sink.stop()
            except Exception:
                pass

    def _ensure_sink(self, src_sr: int, src_ch: int) -> bool:
        app = QApplication.instance()
        if app is None or app.platformName() == "offscreen":
            return False
        try:
            dev = QMediaDevices.defaultAudioOutput()
            if dev.isNull():
                return False
            desired = QAudioFormat()
            desired.setSampleRate(src_sr)
            desired.setChannelCount(min(2, max(1, src_ch)))
            desired.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            fmt = desired if dev.isFormatSupported(desired) else dev.preferredFormat()

            if self._sink is None or self._sink_fmt != fmt:
                self.stop()
                if self._sink is not None:
                    self._sink.deleteLater()
                self._sink = QAudioSink(dev, fmt, self._parent)
                self._sink.setVolume(0.92)
                buf_bytes = max(4096, fmt.bytesPerFrame() * fmt.sampleRate() * 110 // 1000)
                self._sink.setBufferSize(buf_bytes)
                self._sink_fmt = fmt
                self._io = None
            if self._io is None:
                self._io = self._sink.start()
            return self._io is not None
        except Exception:
            return False

    def play_grain(self, ms: int, active_path: str) -> None:
        if not active_path:
            return
        now = time.monotonic()
        if now - self._last_scrub_ts < 0.055 and abs(ms - self._last_ms) < 40:
            return
        self._last_scrub_ts = now
        self._last_ms = ms

        if active_path not in self._pcm_cache:
            self.load_file(active_path)
        entry = self._pcm_cache.get(active_path)
        if entry is None:
            return
        sr, channels, total_frames = entry
        if total_frames <= 0 or sr <= 0:
            return

        if not self._ensure_sink(sr, channels) or self._sink is None or self._io is None or self._sink_fmt is None:
            return

        grain_len = max(1, int(sr * 0.072))
        start = max(0, min(total_frames - 1, int(round(ms * sr / 1000.0))))
        to_read = min(grain_len, total_frames - start)
        if to_read < 8:
            return
        try:
            with sf.SoundFile(active_path) as sf_fh:
                sf_fh.seek(start)
                seg = sf_fh.read(to_read, dtype="float32", always_2d=True)
        except Exception:
            return
        if seg.shape[0] < 8:
            return

        # Smooth raised-cosine fade-in (6ms) and fade-out (14ms) eliminates scrub clicks
        fade_in = min(seg.shape[0] // 3, max(2, int(sr * 0.006)))
        fade_out = min(seg.shape[0] // 2, max(2, int(sr * 0.014)))
        win = np.ones(seg.shape[0], dtype=np.float32)
        win[:fade_in] = np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        win[-fade_out:] = np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
        seg *= win[:, None]

        # Adapt sample rate / channels / sample format to hardware format
        out_sr = self._sink_fmt.sampleRate()
        out_ch = self._sink_fmt.channelCount()
        if out_sr != sr and seg.shape[0] > 1:
            n_out = max(4, int(round(seg.shape[0] * out_sr / sr)))
            xp = np.linspace(0.0, 1.0, seg.shape[0])
            x_new = np.linspace(0.0, 1.0, n_out)
            seg = np.column_stack([np.interp(x_new, xp, seg[:, c]) for c in range(seg.shape[1])]).astype(np.float32)

        if seg.shape[1] != out_ch:
            if out_ch == 1:
                seg = np.mean(seg, axis=1, keepdims=True)
            else:
                mono = seg[:, :1]
                seg = np.repeat(mono, out_ch, axis=1)

        if self._sink_fmt.sampleFormat() == QAudioFormat.SampleFormat.Float:
            raw_bytes = np.clip(seg, -1.0, 1.0).astype(np.float32).tobytes()
        else:
            raw_bytes = (np.clip(seg, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

        # Never reset/restart WASAPI sink mid-drag; skip frame if audio device buffer is still busy
        free = self._sink.bytesFree()
        if free >= max(64, len(raw_bytes) // 3) and self._io is not None:
            self._io.write(raw_bytes[:free])
        self._idle_timer.start()


class AudioPanel(QWidget):
    """Sleek studio bar with A/B comparison player, 4 KPI cards, and leveling mode controls."""

    configChanged = Signal(object)
    relevelRequested = Signal()
    playheadUpdated = Signal(int)
    playheadScrubbed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TransparentContainer")
        self._cfg = AudioLevelingConfig.from_mode("standard")
        self._loading = False
        self._raw_wav: str = ""
        self._proc_wav: str = ""
        self._active_channel: str = "B"
        self._duration_ms: int = 0
        self._pending_seek_ms: int | None = None
        self._preview_end_ms: int | None = None
        self._resume_after_switch: bool = False
        self._scrubber = _PcmScrubber(self)
        self.monitor: StudioMonitor | None = None
        self._video_duration = 0

        self.player = QMediaPlayer(self)
        self.audio_out = QAudioOutput(self)
        self.audio_out.setVolume(0.95)
        self.player.setAudioOutput(self.audio_out)
        self.player.positionChanged.connect(self._on_player_pos)
        self.player.durationChanged.connect(self._on_player_dur)
        self.player.mediaStatusChanged.connect(self._on_media_status)

        self._build_ui()
        self.player.playbackStateChanged.connect(
            lambda state: self._set_playing(state == QMediaPlayer.PlaybackState.PlayingState)
        )
        self.set_config(self._cfg, emit_signal=False)

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 5, 12, 9)
        lay.setSpacing(4)
        seek = QHBoxLayout()
        seek.setSpacing(12)
        self.seek_slider = _SeekSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.setAccessibleName("预览进度")
        self.seek_slider.setToolTip("单击定位，拖动试听，Shift + 拖动每像素微调 1 毫秒，← / → 逐帧")
        self.seek_slider.actionTriggered.connect(lambda _: self._on_slider_moved(self.seek_slider.sliderPosition()))
        self.seek_slider.sliderReleased.connect(self._scrubber.stop)
        self.lbl_time = label("00:00.000 / 00:00.000", "MonoTimeLabel")
        seek.addWidget(self.lbl_time)
        seek.addWidget(self.seek_slider, 1)
        lay.addLayout(seek)

        transport = QHBoxLayout()
        transport.setSpacing(4)
        self.btn_prev = button("", "prev", "上一条字幕  Alt+↑")
        self.btn_play = button("", "play", "播放或暂停  空格", style="TransportPlay", tone="white")
        self.btn_play.setFixedSize(34, 34)
        self.btn_next = button("", "next", "下一条字幕  Alt+↓")
        self.btn_stop = button("", "stop", "停止并回到开头", size=15)
        self.btn_mute = button("", "sound", "静音预览", size=17)
        self.btn_mute.setCheckable(True)
        self.btn_mute.toggled.connect(self._mute)
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_stop.clicked.connect(self.stop_audio)
        for item in (self.btn_prev, self.btn_play, self.btn_next, self.btn_stop):
            transport.addWidget(item)
        transport.addStretch()
        self.ab_track = AnimatedSegmentTrack()
        self.btn_mode_a = QPushButton("A  原声")
        self.btn_mode_b = QPushButton("B  均衡")
        self.ab_group = QButtonGroup(self)
        self.ab_group.setExclusive(True)
        for i, item in enumerate((self.btn_mode_a, self.btn_mode_b)):
            self.ab_group.addButton(item, i)
            self.ab_track.add_segment(item)
        self.btn_mode_b.setChecked(True)
        self.btn_mode_a.clicked.connect(lambda: self.switch_ab("A"))
        self.btn_mode_b.clicked.connect(lambda: self.switch_ab("B"))
        self.ab_track.setToolTip("在相同位置切换试听原声与均衡后的人声")
        transport.addWidget(self.btn_mute)
        transport.addWidget(self.ab_track)
        lay.addLayout(transport)

        # Settings reparent into the inspector. Playback controls stay under the movie.
        self.settings_widget = QWidget(self)
        self.settings_widget.hide()
        settings = QVBoxLayout(self.settings_widget)
        settings.setContentsMargins(17, 14, 17, 12)
        settings.setSpacing(12)
        head = QHBoxLayout()
        self.mode_label = label("人声均衡", "SectionTitle")
        head.addWidget(self.mode_label)
        head.addStretch()
        self.btn_relevel = button("重新均衡本集", "refresh", "用当前参数重新处理选中的音频",
                                  style="SoftAction", tone="accent")
        self.btn_relevel.clicked.connect(self.relevelRequested.emit)
        head.addWidget(self.btn_relevel)
        settings.addLayout(head)

        mode_track = AnimatedSegmentTrack()
        self.btn_light = QPushButton("轻度")
        self.btn_std = QPushButton("标准")
        self.btn_std.setToolTip("标准人声均衡（推荐）")
        self.btn_strong = QPushButton("强力")
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.btn_light, 0)
        self.mode_group.addButton(self.btn_std, 1)
        self.mode_group.addButton(self.btn_strong, 2)
        self.btn_std.setChecked(True)
        mode_track.add_segment(self.btn_light)
        mode_track.add_segment(self.btn_std)
        mode_track.add_segment(self.btn_strong)
        self.btn_light.clicked.connect(lambda: self._apply_preset("light"))
        self.btn_std.clicked.connect(lambda: self._apply_preset("standard"))
        self.btn_strong.clicked.connect(lambda: self._apply_preset("strong"))

        settings.addWidget(mode_track)
        pauses = QHBoxLayout()
        pauses.setSpacing(9)
        pauses.addWidget(label("对白间隙"))
        self.spin_pause_gain = QDoubleSpinBox()
        self.spin_pause_gain.setAccessibleName("对白间隙增益")
        self.spin_pause_gain.setRange(-12.0, 0.0)
        self.spin_pause_gain.setDecimals(1)
        self.spin_pause_gain.setSuffix(" dB")
        self.spin_pause_gain.setMinimumWidth(100)
        self.spin_pause_gain.setToolTip(
            "0 dB 不自动抬高对白间的环境声。可从 −3 dB 开始降低，点击「重新均衡本集」后试听。"
            "间隙中的音效也会一起降低。"
        )
        self.spin_pause_gain.valueChanged.connect(self._on_param_edited)
        pauses.addWidget(self.spin_pause_gain)
        pauses.addWidget(label("0 dB 不提升，负值压低环境声"))
        pauses.addStretch()
        settings.addLayout(pauses)
        options = QHBoxLayout()
        options.setSpacing(8)
        self.btn_adv_toggle = button("高级参数", "sliders")
        self.btn_kpi_toggle = button("响度仪表", "mix")
        for toggle in (self.btn_kpi_toggle, self.btn_adv_toggle):
            toggle.setCheckable(True)
            options.addWidget(toggle)
        options.addStretch()
        self.btn_kpi_toggle.setChecked(True)
        settings.addLayout(options)
        self.adv_widget = QWidget()
        adv_grid = QGridLayout(self.adv_widget)
        adv_grid.setContentsMargins(0, 2, 0, 0)
        adv_grid.setHorizontalSpacing(9)
        adv_grid.setVerticalSpacing(8)
        adv_grid.setColumnStretch(1, 1)
        adv_grid.setColumnStretch(3, 1)

        self.spin_target_lufs = QDoubleSpinBox()
        self.spin_target_lufs.setRange(-26.0, -10.0)
        self.spin_target_lufs.setSingleStep(0.5)
        self.spin_target_lufs.setSuffix(" LUFS")

        self.spin_peak_ceil = QDoubleSpinBox()
        self.spin_peak_ceil.setRange(-6.0, -0.3)
        self.spin_peak_ceil.setSingleStep(0.2)
        self.spin_peak_ceil.setSuffix(" dBTP")

        self.spin_max_boost = QDoubleSpinBox()
        self.spin_max_boost.setRange(3.0, 30.0)
        self.spin_max_boost.setSingleStep(1.0)
        self.spin_max_boost.setSuffix(" dB")

        self.spin_emotion = QDoubleSpinBox()
        self.spin_emotion.setRange(0.0, 0.9)
        self.spin_emotion.setSingleStep(0.05)

        self.spin_gate = QDoubleSpinBox()
        self.spin_gate.setRange(-65.0, -25.0)
        self.spin_gate.setSingleStep(1.0)
        self.spin_gate.setSuffix(" dB")

        self.spin_hp = QSpinBox()
        self.spin_hp.setRange(20, 150)
        self.spin_hp.setSuffix(" Hz")

        self.spin_global_gain = QDoubleSpinBox()
        self.spin_global_gain.setRange(-24, 12)
        self.spin_global_gain.setSuffix(" dB")
        self.chk_denoise = QCheckBox("轻度底噪衰减")
        self.chk_presence = QCheckBox("人声清晰度增强")
        for box in (self.chk_denoise, self.chk_presence):
            box.toggled.connect(self._on_param_edited)
        self.chk_sub_win = QCheckBox("按字幕时间识别对白间隙")
        self.chk_sub_win.setToolTip("字幕齐全时推荐开启。若有漏句或时间明显错位，关闭后仅用语音检测判断。")

        for w in (
            self.spin_global_gain,
            self.spin_target_lufs,
            self.spin_peak_ceil,
            self.spin_max_boost,
            self.spin_emotion,
            self.spin_gate,
            self.spin_hp,
        ):
            w.setFixedHeight(28)
            w.setMinimumWidth(98)
            w.valueChanged.connect(self._on_param_edited)
        self.chk_sub_win.toggled.connect(self._on_param_edited)

        fields = (
            ("目标响度", self.spin_target_lufs), ("峰值上限", self.spin_peak_ceil),
            ("最大提升", self.spin_max_boost), ("情绪保留", self.spin_emotion),
            ("底噪门限", self.spin_gate), ("高通滤波", self.spin_hp),
            ("整体增益", self.spin_global_gain),
        )
        for i, (text, control) in enumerate(fields):
            row, col = divmod(i, 2)
            adv_grid.addWidget(label(text), row, col * 2)
            adv_grid.addWidget(control, row, col * 2 + 1)
        adv_grid.addWidget(self.chk_denoise, 3, 2, 1, 2)
        adv_grid.addWidget(self.chk_presence, 4, 0, 1, 2)
        adv_grid.addWidget(self.chk_sub_win, 5, 0, 1, 4)
        settings.addWidget(self.adv_widget)
        self.adv_widget.hide()
        self.btn_adv_toggle.toggled.connect(self.adv_widget.setVisible)

        self.kpi_container = QWidget()
        grid = QGridLayout(self.kpi_container)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(9)
        self.kpi_before = KpiCard("原声响度", "—", "短时区间 —")
        self.kpi_after = KpiCard("均衡后响度", "—", "目标 -16 LUFS", accent=True)
        self.kpi_lra = KpiCard("动态范围", "—", "语音占比 —")
        self.kpi_peak = KpiCard("真峰值", "—", "增益范围 —")
        for i, item in enumerate((self.kpi_before, self.kpi_after, self.kpi_lra, self.kpi_peak)):
            grid.addWidget(item, i // 2, i % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        settings.addWidget(self.kpi_container)
        self.btn_kpi_toggle.toggled.connect(self.kpi_container.setVisible)
        settings.addWidget(rule())
        tip = label("调整参数或打开旧版工程后，点「重新均衡本集」，再用 A / B 对比试听。双击波形可添加音量点。")
        tip.setWordWrap(True)
        settings.addWidget(tip)
        settings.addStretch()

    def attach_monitor(self, monitor: StudioMonitor) -> None:
        self.monitor = monitor
        monitor.originalPosition.connect(self._on_player_pos)
        monitor.clockSampled.connect(self._on_player_pos)
        monitor.originalPlaying.connect(self._set_playing)
        monitor.originalDuration.connect(self.set_video_duration)
        monitor.toggleRequested.connect(self.toggle_play)

    def set_video_duration(self, duration: int) -> None:
        self._video_duration = max(0, duration)
        if self.player.source().isEmpty():
            self._on_player_dur(self._video_duration)

    def _mute(self, muted: bool) -> None:
        self.audio_out.setMuted(muted)
        if self.monitor:
            self.monitor.set_muted(muted)
        if muted:
            self._scrubber.stop()
        set_icon(self.btn_mute, "mute" if muted else "sound")
        self.btn_mute.setToolTip("恢复预览声音" if muted else "静音预览")

    def _set_playing(self, playing: bool) -> None:
        set_icon(self.btn_play, "pause" if playing else "play", tone="white")
        self.btn_play.setAccessibleName("暂停" if playing else "播放")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "ab_track"):
            small = self.width() < 364
            self.btn_mode_a.setText("A" if small else "A  原声")
            self.btn_mode_b.setText("B" if small else "B  均衡")
            self.btn_stop.setVisible(self.width() >= 302)

    def current_config(self) -> AudioLevelingConfig:
        return deepcopy(self._cfg)

    def set_config(self, cfg: AudioLevelingConfig, *, emit_signal: bool = False) -> None:
        self._loading = True
        self._cfg = deepcopy(cfg)
        self.btn_light.setChecked(cfg.mode == "light")
        self.btn_std.setChecked(cfg.mode == "standard")
        self.btn_strong.setChecked(cfg.mode == "strong")

        self.spin_global_gain.setValue(cfg.output_gain_db)
        self.spin_pause_gain.setValue(cfg.pause_gain_db)
        self.chk_denoise.setChecked(cfg.denoise)
        self.chk_presence.setChecked(cfg.voice_presence)
        self.spin_target_lufs.setValue(cfg.target_lufs)
        self.spin_peak_ceil.setValue(cfg.true_peak_ceiling_dbtp)
        self.spin_max_boost.setValue(cfg.max_boost_db)
        self.spin_emotion.setValue(cfg.emotion_preserve)
        self.spin_gate.setValue(cfg.noise_gate_db)
        self.spin_hp.setValue(int(cfg.highpass_hz))
        self.chk_sub_win.setChecked(cfg.use_subtitle_windows)
        self._loading = False
        if emit_signal:
            self.configChanged.emit(self.current_config())

    def _apply_preset(self, mode: str) -> None:
        pts = deepcopy(self._cfg.manual_points)
        new_cfg = AudioLevelingConfig.from_mode(mode)  # type: ignore[arg-type]
        new_cfg.manual_points = pts
        new_cfg.pause_gain_db = self._cfg.pause_gain_db
        self.set_config(new_cfg, emit_signal=True)

    def _on_param_edited(self) -> None:
        if self._loading:
            return
        self._cfg.output_gain_db = self.spin_global_gain.value()
        self._cfg.pause_gain_db = self.spin_pause_gain.value()
        self._cfg.denoise = self.chk_denoise.isChecked()
        self._cfg.voice_presence = self.chk_presence.isChecked()
        self._cfg.target_lufs = self.spin_target_lufs.value()
        self._cfg.true_peak_ceiling_dbtp = self.spin_peak_ceil.value()
        self._cfg.max_boost_db = self.spin_max_boost.value()
        self._cfg.emotion_preserve = self.spin_emotion.value()
        self._cfg.noise_gate_db = self.spin_gate.value()
        self._cfg.highpass_hz = float(self.spin_hp.value())
        self._cfg.use_subtitle_windows = self.chk_sub_win.isChecked()
        self.configChanged.emit(self.current_config())

    def _active_wav_path(self) -> str:
        sources = (self._proc_wav, self._raw_wav) if self._active_channel == "B" else (self._raw_wav, self._proc_wav)
        return next((p for p in sources if p and Path(p).is_file()), "")

    def set_audio_sources(self, raw_wav: str, processed_wav: str, report: AudioAnalysisReport | None) -> None:
        self._scrubber.invalidate_cache()
        self._preview_end_ms = self._pending_seek_ms = None
        self._resume_after_switch = False
        self.player.stop()
        self._set_playing(False)
        self._raw_wav = raw_wav
        self._proc_wav = processed_wav
        raw_available = bool(raw_wav and Path(raw_wav).is_file())
        processed_available = bool(processed_wav and Path(processed_wav).is_file())
        self.btn_mode_a.setEnabled(raw_available)
        self.btn_mode_b.setEnabled(processed_available)
        # A disabled parent during a batch does not mean that a track is missing.
        if raw_available != processed_available:
            self._active_channel = "A" if raw_available else "B"
        self._sync_ab_buttons()
        if report:
            self.kpi_before.set_metric(
                f"{report.before_lufs:.1f} LUFS",
                f"短时 [{report.before_short_term_min_lufs:.1f}, {report.before_short_term_max_lufs:.1f}]",
            )
            self.kpi_after.set_metric(
                f"{report.after_lufs:.1f} LUFS",
                f"短时 [{report.after_short_term_min_lufs:.1f}, {report.after_short_term_max_lufs:.1f}]",
            )
            self.kpi_lra.set_metric(
                f"{report.before_lra_lu:.1f} → {report.after_lra_lu:.1f} LU",
                f"语音占比 {report.speech_ratio * 100:.1f}%",
            )
            self.kpi_peak.set_metric(
                f"{report.after_true_peak_dbtp:.1f} dBTP",
                f"增益 {report.min_applied_gain_db:+.1f} ~ {report.max_applied_gain_db:+.1f} dB",
            )
        else:
            self.kpi_before.set_metric("-", "短时区间 -")
            self.kpi_after.set_metric("-", f"目标 {self._cfg.target_lufs:.0f} LUFS")
            self.kpi_lra.set_metric("-", "语音占比 -")
            self.kpi_peak.set_metric("-", "增益范围 -")

        target = self._active_wav_path()
        if target:
            self.player.setSource(QUrl.fromLocalFile(target))
            self._scrubber.load_file(target)
        else:
            self.player.setSource(QUrl())
            self._on_player_dur(self._video_duration)
            self._on_player_pos(0)
        self.ab_track.setVisible(bool(target))

    def _sync_ab_buttons(self) -> None:
        (self.btn_mode_b if self._active_channel == "B" else self.btn_mode_a).setChecked(True)

    def switch_ab(self, channel: str) -> None:
        target = {"A": self._raw_wav, "B": self._proc_wav}.get(channel)
        if channel == self._active_channel or not target or not Path(target).is_file():
            self._sync_ab_buttons()
            return
        self._scrubber.stop()
        self._active_channel = channel
        self._sync_ab_buttons()
        url = QUrl.fromLocalFile(target)
        if self.player.source() == url:
            return
        # Rapid A/B switches can occur before the previous file finished loading.
        if self._pending_seek_ms is None:
            self._pending_seek_ms = self.player.position()
        self._resume_after_switch |= self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        self.player.setSource(url)
        self._scrubber.load_file(target)

    def _on_media_status(self, status: QMediaPlayer.MediaStatus) -> None:
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self._preview_end_ms = None
            self._set_playing(False)
        if status == QMediaPlayer.MediaStatus.LoadedMedia and self._pending_seek_ms is not None:
            pos = self._pending_seek_ms
            resume = self._resume_after_switch
            self._pending_seek_ms = None
            self._resume_after_switch = False
            self.player.setPosition(pos)
            if resume:
                self.player.play()
                self._set_playing(True)

    def play_interval(self, start_ms: int, end_ms: int, *, processed: bool = False) -> None:
        """Audition a bounded excerpt without altering the mix or system volume."""
        if end_ms <= start_ms:
            return
        self._scrubber.stop()
        # A transcript review should start with the original recording. The
        # operator can still switch to B during playback for comparison.
        if processed and self._proc_wav and Path(self._proc_wav).is_file():
            self._active_channel = "B"
            self.btn_mode_b.setChecked(True)
        elif self._raw_wav and Path(self._raw_wav).is_file():
            self._active_channel = "A"
            self.btn_mode_a.setChecked(True)
        target = self._active_wav_path()
        if not target:
            if self.monitor and self.monitor.standalone:
                self._preview_end_ms = end_ms
                self.monitor.play_from(start_ms)
            return
        self._preview_end_ms = end_ms
        if self.player.source() != QUrl.fromLocalFile(target):
            self._pending_seek_ms = max(0, start_ms)
            self._resume_after_switch = True
            self.player.setSource(QUrl.fromLocalFile(target))
            self._scrubber.load_file(target)
            return
        if self.player.mediaStatus() == QMediaPlayer.MediaStatus.LoadingMedia:
            self._pending_seek_ms = max(0, start_ms)
            self._resume_after_switch = True
            return
        self.player.setPosition(max(0, start_ms))
        self.player.play()
        self._set_playing(True)

    def toggle_play(self) -> None:
        if not self.isEnabled():
            return
        self._preview_end_ms = None
        self._scrubber.stop()
        if not self.player.source().isValid():
            target = self._active_wav_path()
            if target:
                self.player.setSource(QUrl.fromLocalFile(target))
            else:
                if self.monitor and self.monitor.standalone:
                    self.monitor.toggle_original()
                return
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self._set_playing(False)
        else:
            self.player.play()
            self._set_playing(True)

    def _toggle_play(self) -> None:
        self.toggle_play()

    def pause_preview(self) -> None:
        """Silence the preview without resetting the playhead, even during an A/B switch."""
        self._preview_end_ms = None
        self._resume_after_switch = False
        self._scrubber.stop()
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        if self.monitor:
            self.monitor.pause_original()
        self._set_playing(False)

    def stop_audio(self) -> None:
        self._preview_end_ms = self._pending_seek_ms = None
        self._resume_after_switch = False
        self._scrubber.stop()
        self.player.stop()
        if self.monitor:
            self.monitor.stop_original()
        self._set_playing(False)

    def release_sources(self) -> None:
        """Stop playback and release file handles held by QMediaPlayer on Windows."""
        self._scrubber.invalidate_cache()
        self._preview_end_ms = self._pending_seek_ms = None
        self._resume_after_switch = False
        self.player.stop()
        self._set_playing(False)
        self.player.setSource(QUrl())
        if self.monitor:
            self.monitor.release()
        self._raw_wav = self._proc_wav = ""
        app = QApplication.instance()
        if app is not None:
            app.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

    def seek_to_ms(self, ms: int) -> None:
        if self._preview_end_ms is not None:
            self.player.pause()
            if self.monitor:
                self.monitor.pause_original()
            self._set_playing(False)
            self._preview_end_ms = self._pending_seek_ms = None
            self._resume_after_switch = False
        clamped = max(0, min(self._duration_ms, ms) if self._duration_ms > 0 else ms)
        if self.monitor and self.monitor.standalone:
            self.monitor.seek(clamped)
        else:
            if self.player.mediaStatus() == QMediaPlayer.MediaStatus.LoadingMedia:
                self._pending_seek_ms = clamped
            self.player.setPosition(clamped)
            if self.monitor and self.monitor.position_ms != clamped:
                self.monitor.seek(clamped)
        if self._duration_ms > 0 and not self.seek_slider.isSliderDown():
            self.seek_slider.setValue(clamped)
        self.lbl_time.setText(f"{_fmt_ms(clamped)} / {_fmt_ms(self._duration_ms)}")
        if self.monitor and self.monitor.standalone:
            self.playheadUpdated.emit(clamped)

    def scrub_to_ms(self, ms: int) -> None:
        """Move playhead continuously with real-time PCM audio preview while paused."""
        clamped = max(0, min(self._duration_ms, ms) if self._duration_ms > 0 else ms)
        self.seek_to_ms(clamped)
        self.playheadScrubbed.emit(clamped)
        if not self.btn_mute.isChecked() and self.player.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
            target = self._active_wav_path()
            if target:
                self._scrubber.play_grain(clamped, target)

    def _on_slider_moved(self, val: int) -> None:
        if self._duration_ms <= 0:
            return
        self.scrub_to_ms(val)

    def _on_player_pos(self, pos_ms: int) -> None:
        if self._preview_end_ms is not None and pos_ms >= self._preview_end_ms:
            self._preview_end_ms = None
            if self.monitor:
                self.monitor.pause_original()
            self.player.pause()
            self._set_playing(False)
        if self._duration_ms > 0 and not self.seek_slider.isSliderDown():
            self.seek_slider.setValue(pos_ms)
        self.lbl_time.setText(f"{_fmt_ms(pos_ms)} / {_fmt_ms(self._duration_ms)}")
        self.playheadUpdated.emit(pos_ms)

    def _on_player_dur(self, dur_ms: int) -> None:
        self._duration_ms = max(0, dur_ms or self._video_duration)
        self.seek_slider.setRange(0, self._duration_ms)
        pos = self.monitor.position_ms if self.monitor and self.monitor.standalone else self.player.position()
        self.seek_slider.setValue(pos)
        self.lbl_time.setText(f"{_fmt_ms(pos)} / {_fmt_ms(self._duration_ms)}")
