import sys
import math
import threading
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
import soundfile as sf

from PySide6.QtCore import Qt, QTimer, QPointF
from PySide6.QtGui import QColor, QPainter, QPen, QBrush, QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QListWidget, QListWidgetItem, QFileDialog,
    QSlider, QDoubleSpinBox, QComboBox, QGroupBox, QFormLayout,
    QProgressBar, QMessageBox, QCheckBox, QSplitter, QScrollArea
)


SAMPLE_RATE = 44100
BLOCK_SIZE = 1024
MIN_DB = -60.0
MAX_DB = 12.0


@dataclass
class AudioClip:
    start: float
    audio: np.ndarray
    sample_rate: int
    waveform: np.ndarray = None

    def __post_init__(self):
        self.refresh_waveform()

    def refresh_waveform(self):
        mono = np.mean(self.audio, axis=1) if self.audio.ndim == 2 else self.audio
        if len(mono) == 0:
            self.waveform = np.zeros(1, dtype=np.float32)
            return
        bins = min(500, len(mono))
        chunk = max(1, int(math.ceil(len(mono) / bins)))
        values = []
        for start in range(0, len(mono), chunk):
            part = mono[start:start + chunk]
            values.append(float(np.max(np.abs(part))) if len(part) else 0.0)
        self.waveform = np.asarray(values, dtype=np.float32)

    @property
    def duration(self):
        return len(self.audio) / self.sample_rate if self.sample_rate else 0.0

    @property
    def end(self):
        return self.start + self.duration


@dataclass
class AudioTrack:
    name: str
    path: str
    audio: np.ndarray
    sample_rate: int
    gain_db: float = 0.0
    pan: float = 0.0       # -1.0 left, +1.0 right
    depth: float = 0.0     # -1.0 front, +1.0 back (visual/experimental)
    muted: bool = False
    solo: bool = False
    clips: list = None

    def __post_init__(self):
        if self.clips is None:
            self.clips = [AudioClip(0.0, self.audio, self.sample_rate)]

    @property
    def duration(self):
        return max((clip.end for clip in self.clips), default=0.0)


class AudioEngine:
    """Small real-time stereo mixer using sounddevice."""

    def __init__(self):
        self.tracks = []
        self.position = 0
        self.playing = False
        self.stream = None
        self.lock = threading.RLock()
        self.last_peak = 0.0
        self.last_rms = 0.0
        self.output_frames = 0
        self.error_message = ""
        self.use_depth = False

    def set_tracks(self, tracks):
        with self.lock:
            self.tracks = tracks

    def start(self, start_seconds=0.0):
        with self.lock:
            if self.playing:
                return
            if not self.tracks or not any(t.clips for t in self.tracks):
                raise RuntimeError("Please add at least one audio clip first.")
            self.position = max(0, int(start_seconds * SAMPLE_RATE))
            self.output_frames = self.position
            self.playing = True

        try:
            self.stream = sd.OutputStream(
                samplerate=SAMPLE_RATE,
                channels=2,
                dtype="float32",
                blocksize=BLOCK_SIZE,
                callback=self._audio_callback,
            )
            self.stream.start()
        except Exception:
            with self.lock:
                self.playing = False
            self.stream = None
            raise

    def stop(self):
        with self.lock:
            self.playing = False
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def _audio_callback(self, outdata, frames, time_info, status):
        outdata.fill(0)
        with self.lock:
            if not self.playing:
                raise sd.CallbackStop

            tracks = list(self.tracks)
            timeline_start = self.position / SAMPLE_RATE
            timeline_end = (self.position + frames) / SAMPLE_RATE
            max_end = max((clip.end for t in tracks for clip in t.clips), default=0.0)
            if timeline_start >= max_end:
                self.playing = False
                raise sd.CallbackStop

            active_solo = any(t.solo for t in tracks)
            mix = np.zeros((frames, 2), dtype=np.float32)

            for track in tracks:
                if track.muted or (active_solo and not track.solo):
                    continue
                gain = 10.0 ** (track.gain_db / 20.0)
                pan_angle = (max(-1.0, min(1.0, track.pan)) + 1.0) * math.pi / 4.0
                left_gain = math.cos(pan_angle)
                right_gain = math.sin(pan_angle)
                depth_gain = (1.0 - 0.30 * ((track.depth + 1.0) / 2.0)) if self.use_depth else 1.0

                for clip in list(track.clips):
                    overlap_start = max(timeline_start, clip.start)
                    overlap_end = min(timeline_end, clip.end)
                    if overlap_end <= overlap_start:
                        continue

                    out_start = max(0, int(round((overlap_start - timeline_start) * SAMPLE_RATE)))
                    out_end = min(frames, int(round((overlap_end - timeline_start) * SAMPLE_RATE)))
                    if out_end <= out_start:
                        continue

                    source_start = max(0, int((overlap_start - clip.start) * clip.sample_rate))
                    source_end = min(len(clip.audio), int((overlap_end - clip.start) * clip.sample_rate))
                    segment = clip.audio[source_start:source_end]
                    if segment.ndim == 2:
                        mono = np.mean(segment, axis=1)
                    else:
                        mono = segment

                    target_len = out_end - out_start
                    if len(mono) == 0:
                        continue
                    if len(mono) != target_len:
                        if len(mono) == 1:
                            mono = np.full(target_len, mono[0], dtype=np.float32)
                        else:
                            old_x = np.linspace(0.0, 1.0, len(mono), endpoint=False)
                            new_x = np.linspace(0.0, 1.0, target_len, endpoint=False)
                            mono = np.interp(new_x, old_x, mono).astype(np.float32)

                    mix[out_start:out_end, 0] += mono * gain * left_gain * depth_gain
                    mix[out_start:out_end, 1] += mono * gain * right_gain * depth_gain

            np.clip(mix, -1.0, 1.0, out=mix)
            outdata[:] = mix
            self.last_peak = float(np.max(np.abs(mix))) if mix.size else 0.0
            self.last_rms = float(np.sqrt(np.mean(mix * mix))) if mix.size else 0.0
            self.position += frames
            self.output_frames = self.position


class RadarWidget(QWidget):
    """Interactive 2D stereo/surround position display."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 360)
        self.view_mode = "Stereo"
        self.tracks = []
        self.selected_index = -1
        self.on_position_changed = None
        self.dragging_index = -1

    def set_data(self, tracks, selected_index):
        self.tracks = tracks
        self.selected_index = selected_index
        self.update()

    def set_view_mode(self, mode):
        self.view_mode = mode
        self.update()

    def _plot_rect(self):
        return self.rect().adjusted(45, 28, -25, -42)

    def _point_to_pixel(self, pan, depth):
        r = self._plot_rect()
        cx = r.center().x()
        cy = r.center().y()
        x = cx + pan * (r.width() * 0.43)
        if self.view_mode == "Stereo":
            y = cy
        else:
            # Front is near the top, back near the bottom.
            y = cy + depth * (r.height() * 0.40)
        return QPointF(x, y)

    def _pixel_to_position(self, point):
        r = self._plot_rect()
        cx = r.center().x()
        cy = r.center().y()
        pan = (point.x() - cx) / max(1.0, r.width() * 0.43)
        pan = max(-1.0, min(1.0, pan))
        if self.view_mode == "Stereo":
            depth = 0.0
        else:
            depth = (point.y() - cy) / max(1.0, r.height() * 0.40)
            depth = max(-1.0, min(1.0, depth))
        return pan, depth

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#111827"))

        r = self._plot_rect()
        cx, cy = r.center().x(), r.center().y()

        p.setPen(QPen(QColor("#334155"), 1))
        if self.view_mode == "Stereo":
            for frac in (0.25, 0.5, 0.75, 1.0):
                x1 = cx - r.width() * 0.43 * frac
                x2 = cx + r.width() * 0.43 * frac
                p.drawLine(QPointF(x1, cy - 45), QPointF(x1, cy + 45))
                p.drawLine(QPointF(x2, cy - 45), QPointF(x2, cy + 45))
            p.drawLine(QPointF(r.left(), cy), QPointF(r.right(), cy))
            p.setPen(QColor("#cbd5e1"))
            p.drawText(12, int(cy + 5), "L")
            p.drawText(int(self.width() - 28), int(cy + 5), "R")
            p.drawText(int(cx - 27), int(cy - 58), "CENTER")
            p.setPen(QColor("#94a3b8"))
            p.drawText(int(cx - 30), int(r.bottom() + 25), "Stereo field")
        else:
            # Surround-style 2D map: concentric guides and axes.
            radius = min(r.width() * 0.43, r.height() * 0.40)
            for frac in (0.33, 0.66, 1.0):
                p.drawEllipse(QPointF(cx, cy), radius * frac, radius * frac)
            p.drawLine(QPointF(cx - radius, cy), QPointF(cx + radius, cy))
            p.drawLine(QPointF(cx, cy - radius), QPointF(cx, cy + radius))
            p.setPen(QColor("#cbd5e1"))
            p.drawText(int(cx - 24), int(cy - radius - 10), "FRONT")
            p.drawText(int(cx - 20), int(cy + radius + 22), "BACK")
            p.drawText(int(cx - radius - 35), int(cy + 5), "LEFT")
            p.drawText(int(cx + radius + 8), int(cy + 5), "RIGHT")
            p.setPen(QColor("#94a3b8"))
            p.drawText(int(cx - 40), int(r.bottom() + 25), "Surround map (2D)")

        # Listener at the center.
        p.setPen(QPen(QColor("#e2e8f0"), 2))
        p.setBrush(QBrush(QColor("#64748b")))
        p.drawEllipse(QPointF(cx, cy), 9, 9)
        p.setPen(QColor("#e2e8f0"))
        p.drawText(int(cx + 12), int(cy - 10), "Listener")

        # Draw tracks.
        for i, track in enumerate(self.tracks):
            pos = self._point_to_pixel(track.pan, track.depth)
            selected = (i == self.selected_index)
            diameter = 18 + max(0.0, min(12.0, (track.gain_db + 60.0) / 6.0))
            color = QColor("#38bdf8") if selected else QColor("#f59e0b")
            p.setPen(QPen(QColor("#f8fafc"), 2 if selected else 1))
            p.setBrush(QBrush(color))
            p.drawEllipse(pos, diameter / 2, diameter / 2)
            p.setPen(QColor("#f8fafc"))
            label = track.name[:18]
            p.drawText(int(pos.x() + diameter / 2 + 5), int(pos.y() + 4), label)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        point = event.position()
        nearest = -1
        nearest_dist = 1e9
        for i, track in enumerate(self.tracks):
            pos = self._point_to_pixel(track.pan, track.depth)
            dist = math.hypot(point.x() - pos.x(), point.y() - pos.y())
            if dist < nearest_dist and dist < 28:
                nearest, nearest_dist = i, dist
        if nearest >= 0:
            self.dragging_index = nearest
            if self.on_position_changed:
                self.on_position_changed(nearest, *self._pixel_to_position(point))

    def mouseMoveEvent(self, event):
        if self.dragging_index >= 0 and self.on_position_changed:
            self.on_position_changed(
                self.dragging_index,
                *self._pixel_to_position(event.position())
            )

    def mouseReleaseEvent(self, event):
        self.dragging_index = -1


class TimelineWidget(QWidget):
    """Simple multitrack timeline. Clips can be selected and dragged horizontally."""
    SCALE = 90.0  # pixels per second
    ROW_H = 52
    LEFT = 92
    TOP = 30

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tracks = []
        self.playhead = 0.0
        self.selected = None  # (track_index, clip_index)
        self.on_select = None
        self.on_seek = None
        self.on_move = None
        self.dragging = None
        self.drag_offset = 0.0
        self.setMinimumHeight(130)

    def set_data(self, tracks, selected=None, playhead=None):
        self.tracks = tracks
        if selected is not None:
            self.selected = selected
        if playhead is not None:
            self.playhead = playhead
        max_end = max((c.end for t in tracks for c in t.clips), default=8.0)
        self.setMinimumWidth(max(900, int(self.LEFT + (max_end + 3) * self.SCALE)))
        self.setMinimumHeight(self.TOP + max(1, len(tracks)) * self.ROW_H + 28)
        self.update()

    def _clip_rect(self, ti, clip):
        x = self.LEFT + clip.start * self.SCALE
        y = self.TOP + ti * self.ROW_H + 7
        w = max(8, clip.duration * self.SCALE)
        return (x, y, w, self.ROW_H - 14)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor('#0b1220'))
        max_seconds = max(8, int((self.width() - self.LEFT) / self.SCALE) + 1)
        p.setFont(QFont('Arial', 8))
        for sec in range(max_seconds + 1):
            x = self.LEFT + sec * self.SCALE
            p.setPen(QPen(QColor('#263449'), 1))
            p.drawLine(int(x), 18, int(x), self.height() - 8)
            p.setPen(QColor('#94a3b8'))
            p.drawText(int(x + 3), 14, f'{sec}s')
        for ti, track in enumerate(self.tracks):
            y = self.TOP + ti * self.ROW_H
            p.setPen(QPen(QColor('#243247'), 1))
            p.drawLine(0, y + self.ROW_H, self.width(), y + self.ROW_H)
            p.setPen(QColor('#cbd5e1'))
            p.drawText(8, y + 24, track.name[:13])
            for ci, clip in enumerate(track.clips):
                x, cy, w, h = self._clip_rect(ti, clip)
                selected = self.selected == (ti, ci)
                color = QColor('#0284c7') if selected else QColor('#475569')
                p.setBrush(QBrush(color))
                p.setPen(QPen(QColor('#7dd3fc') if selected else QColor('#64748b'), 2 if selected else 1))
                p.drawRoundedRect(int(x), int(cy), int(w), int(h), 5, 5)
                # Draw a lightweight waveform preview inside each clip.
                wave = clip.waveform if clip.waveform is not None else np.zeros(1)
                inner_w = max(1, int(w) - 12)
                mid_y = cy + h * 0.63
                amp_h = max(2.0, h * 0.25)
                p.setPen(QPen(QColor('#bae6fd'), 1))
                for wi in range(min(inner_w, len(wave))):
                    source_i = min(len(wave) - 1, int(wi * len(wave) / inner_w))
                    amp = float(wave[source_i])
                    px = int(x + 6 + wi)
                    p.drawLine(px, int(mid_y - amp * amp_h), px, int(mid_y + amp * amp_h))
                p.setPen(QColor('#f8fafc'))
                p.drawText(int(x + 7), int(cy + 15), f'{clip.start:.2f}s  ({clip.duration:.2f}s)')
        # Playhead
        px = self.LEFT + self.playhead * self.SCALE
        p.setPen(QPen(QColor('#f97316'), 2))
        p.drawLine(int(px), 18, int(px), self.height() - 8)
        p.setBrush(QBrush(QColor('#f97316')))
        p.drawPolygon([QPointF(px - 6, 18), QPointF(px + 6, 18), QPointF(px, 26)])

    def mousePressEvent(self, event):
        point = event.position()
        seconds = max(0.0, (point.x() - self.LEFT) / self.SCALE)
        if event.button() == Qt.MouseButton.LeftButton:
            for ti, track in enumerate(self.tracks):
                for ci, clip in enumerate(track.clips):
                    x, y, w, h = self._clip_rect(ti, clip)
                    if x <= point.x() <= x + w and y <= point.y() <= y + h:
                        self.selected = (ti, ci)
                        self.dragging = (ti, ci)
                        self.drag_offset = seconds - clip.start
                        # Clicking a clip also places the playhead at that point,
                        # so split/trim tools can be used without clicking outside it.
                        self.playhead = seconds
                        if self.on_select:
                            self.on_select(ti, ci)
                        if self.on_seek:
                            self.on_seek(seconds)
                        self.update()
                        return
            self.playhead = seconds
            if self.on_seek:
                self.on_seek(seconds)
            self.update()

    def mouseMoveEvent(self, event):
        if self.dragging is None:
            return
        ti, ci = self.dragging
        if ti < len(self.tracks) and ci < len(self.tracks[ti].clips):
            new_start = max(0.0, (event.position().x() - self.LEFT) / self.SCALE - self.drag_offset)
            if self.on_move:
                self.on_move(ti, ci, new_start)

    def mouseReleaseEvent(self, event):
        self.dragging = None


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sonar Map — Prototype")
        self.resize(1100, 720)

        self.tracks = []
        self.selected_index = -1
        self.selected_clip_index = 0
        self.playhead = 0.0
        self.engine = AudioEngine()

        self._build_ui()
        self._apply_style()
        self._refresh_all()
        self.depth_spin.setEnabled(False)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update_meters)
        self.timer.start(50)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        header = QHBoxLayout()
        title = QLabel("SONAR MAP")
        title.setStyleSheet("font-size: 24px; font-weight: 700; letter-spacing: 3px;")
        subtitle = QLabel("Audio Positioning & Visualization")
        subtitle.setStyleSheet("color: #94a3b8;")
        header.addWidget(title)
        header.addSpacing(18)
        header.addWidget(subtitle)
        header.addStretch()
        root.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        # Left side: track list and transport.
        left = QWidget()
        left_layout = QVBoxLayout(left)
        track_group = QGroupBox("Audio Tracks")
        track_layout = QVBoxLayout(track_group)
        self.track_list = QListWidget()
        self.track_list.currentRowChanged.connect(self._select_track)
        track_layout.addWidget(self.track_list)

        track_buttons = QHBoxLayout()
        add_btn = QPushButton("+ Add Audio")
        add_btn.clicked.connect(self._add_audio)
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._remove_track)
        track_buttons.addWidget(add_btn)
        track_buttons.addWidget(remove_btn)
        track_layout.addLayout(track_buttons)
        left_layout.addWidget(track_group, 1)

        transport_group = QGroupBox("Playback")
        transport_layout = QVBoxLayout(transport_group)
        transport_buttons = QHBoxLayout()
        self.play_btn = QPushButton("▶ Play")
        self.play_btn.clicked.connect(self._play)
        self.stop_btn = QPushButton("■ Stop")
        self.stop_btn.clicked.connect(self._stop)
        transport_buttons.addWidget(self.play_btn)
        transport_buttons.addWidget(self.stop_btn)
        transport_layout.addLayout(transport_buttons)
        self.status_label = QLabel("Ready — add audio files, then arrange clips on the timeline.")
        self.status_label.setWordWrap(True)
        transport_layout.addWidget(self.status_label)
        left_layout.addWidget(transport_group)
        splitter.addWidget(left)

        # Center: radar.
        center = QWidget()
        center_layout = QVBoxLayout(center)
        view_row = QHBoxLayout()
        view_row.addWidget(QLabel("Visualization:"))
        self.view_combo = QComboBox()
        self.view_combo.addItems(["Stereo", "Surround"])
        self.view_combo.currentTextChanged.connect(self._change_view)
        view_row.addWidget(self.view_combo)
        view_row.addStretch()
        center_layout.addLayout(view_row)

        self.radar = RadarWidget()
        self.radar.on_position_changed = self._drag_position
        center_layout.addWidget(self.radar, 1)
        hint = QLabel("Tip: click a track marker and drag it to change its position.")
        hint.setStyleSheet("color: #94a3b8;")
        center_layout.addWidget(hint)
        splitter.addWidget(center)

        # Right: selected track controls and meters.
        right = QWidget()
        right_layout = QVBoxLayout(right)

        controls = QGroupBox("Selected Track")
        form = QFormLayout(controls)

        self.track_name_label = QLabel("No track selected")
        form.addRow("Name:", self.track_name_label)

        self.gain_slider = QSlider(Qt.Orientation.Horizontal)
        self.gain_slider.setRange(int(MIN_DB * 10), int(MAX_DB * 10))
        self.gain_slider.setValue(0)
        self.gain_value = QLabel("0.0 dB")
        self.gain_spin = QDoubleSpinBox()
        self.gain_spin.setRange(MIN_DB, MAX_DB)
        self.gain_spin.setDecimals(1)
        self.gain_spin.setSingleStep(0.1)
        self.gain_spin.setKeyboardTracking(False)
        self.gain_spin.setSuffix(" dB")
        self.gain_spin.setFixedWidth(92)
        gain_row = QHBoxLayout()
        gain_row.addWidget(self.gain_slider, 1)
        gain_row.addWidget(self.gain_spin)
        gain_widget = QWidget()
        gain_widget.setLayout(gain_row)
        self.gain_slider.valueChanged.connect(self._gain_changed)
        self.gain_spin.valueChanged.connect(self._gain_spin_changed)
        form.addRow("Gain:", gain_widget)

        self.pan_slider = QSlider(Qt.Orientation.Horizontal)
        self.pan_slider.setRange(-100, 100)
        self.pan_slider.setValue(0)
        self.pan_value = QLabel("Center")
        self.pan_spin = QDoubleSpinBox()
        self.pan_spin.setRange(-100, 100)
        self.pan_spin.setDecimals(0)
        self.pan_spin.setSingleStep(1)
        self.pan_spin.setKeyboardTracking(False)
        self.pan_spin.setSuffix(" %")
        self.pan_spin.setFixedWidth(92)
        pan_row = QHBoxLayout()
        pan_row.addWidget(self.pan_slider, 1)
        pan_row.addWidget(self.pan_spin)
        pan_widget = QWidget()
        pan_widget.setLayout(pan_row)
        self.pan_slider.valueChanged.connect(self._pan_changed)
        self.pan_spin.valueChanged.connect(self._pan_spin_changed)
        form.addRow("Pan:", pan_widget)

        self.depth_slider = QSlider(Qt.Orientation.Horizontal)
        self.depth_slider.setRange(-100, 100)
        self.depth_slider.setValue(0)
        self.depth_value = QLabel("Center")
        self.depth_spin = QDoubleSpinBox()
        self.depth_spin.setRange(-100, 100)
        self.depth_spin.setDecimals(0)
        self.depth_spin.setSingleStep(1)
        self.depth_spin.setKeyboardTracking(False)
        self.depth_spin.setSuffix(" %")
        self.depth_spin.setFixedWidth(92)
        depth_row = QHBoxLayout()
        depth_row.addWidget(self.depth_slider, 1)
        depth_row.addWidget(self.depth_spin)
        depth_widget = QWidget()
        depth_widget.setLayout(depth_row)
        self.depth_slider.valueChanged.connect(self._depth_changed)
        self.depth_spin.valueChanged.connect(self._depth_spin_changed)
        form.addRow("Front / Back:", depth_widget)

        self.mute_check = QCheckBox("Mute")
        self.mute_check.stateChanged.connect(self._mute_changed)
        self.solo_check = QCheckBox("Solo")
        self.solo_check.stateChanged.connect(self._solo_changed)
        flags = QHBoxLayout()
        flags.addWidget(self.mute_check)
        flags.addWidget(self.solo_check)
        flags_widget = QWidget()
        flags_widget.setLayout(flags)
        form.addRow("Track:", flags_widget)

        right_layout.addWidget(controls)

        meters = QGroupBox("Master Output Meter")
        meters_layout = QFormLayout(meters)
        self.peak_label = QLabel("-∞ dBFS")
        self.rms_label = QLabel("-∞ dBFS")
        self.peak_bar = QProgressBar()
        self.rms_bar = QProgressBar()
        self.peak_bar.setRange(0, 80)
        self.rms_bar.setRange(0, 80)
        meters_layout.addRow("Peak:", self.peak_label)
        meters_layout.addRow("", self.peak_bar)
        meters_layout.addRow("RMS:", self.rms_label)
        meters_layout.addRow("", self.rms_bar)
        right_layout.addWidget(meters)

        info = QLabel(
            "Gain changes track level.\n"
            "Pan changes left/right placement.\n"
            "Front/Back is an experimental depth cue.\n\n"
            "Prototype output: Stereo only."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #94a3b8; padding: 8px;")
        right_layout.addWidget(info)
        right_layout.addStretch()
        splitter.addWidget(right)

        splitter.setSizes([230, 570, 300])

        # Timeline and basic clip-editing tools.
        timeline_group = QGroupBox("Multitrack Timeline")
        timeline_layout = QVBoxLayout(timeline_group)
        edit_row = QHBoxLayout()
        self.split_btn = QPushButton("Split at Playhead")
        self.split_btn.clicked.connect(self._split_clip)
        self.trim_left_btn = QPushButton("Trim Left")
        self.trim_left_btn.clicked.connect(self._trim_left)
        self.trim_right_btn = QPushButton("Trim Right")
        self.trim_right_btn.clicked.connect(self._trim_right)
        self.join_btn = QPushButton("Join Adjacent")
        self.join_btn.clicked.connect(self._join_clips)
        self.delete_clip_btn = QPushButton("Delete Clip")
        self.delete_clip_btn.clicked.connect(self._delete_clip)
        for btn in (self.split_btn, self.trim_left_btn, self.trim_right_btn, self.join_btn, self.delete_clip_btn):
            edit_row.addWidget(btn)
        edit_row.addStretch()
        timeline_layout.addLayout(edit_row)
        self.timeline = TimelineWidget()
        self.timeline.on_select = self._select_clip
        self.timeline.on_seek = self._seek_timeline
        self.timeline.on_move = self._move_clip
        self.timeline_scroll = QScrollArea()
        self.timeline_scroll.setWidgetResizable(False)
        self.timeline_scroll.setWidget(self.timeline)
        self.timeline_scroll.setMinimumHeight(170)
        timeline_layout.addWidget(self.timeline_scroll)
        root.addWidget(timeline_group)

    def _selected_clip(self):
        if 0 <= self.selected_index < len(self.tracks):
            track = self.tracks[self.selected_index]
            if 0 <= self.selected_clip_index < len(track.clips):
                return track, track.clips[self.selected_clip_index]
        return None, None

    def _select_clip(self, track_index, clip_index):
        self.track_list.setCurrentRow(track_index)
        self.selected_index = track_index
        self.selected_clip_index = clip_index
        self._load_controls(self.tracks[track_index])
        self._refresh_timeline()

    def _seek_timeline(self, seconds):
        self.playhead = seconds
        self.engine.stop()
        self.engine.position = int(seconds * SAMPLE_RATE)
        self.status_label.setText(f"Playhead: {seconds:.2f} s")
        self._refresh_timeline()

    def _move_clip(self, track_index, clip_index, new_start):
        if track_index >= len(self.tracks) or clip_index >= len(self.tracks[track_index].clips):
            return
        self.tracks[track_index].clips[clip_index].start = new_start
        self.selected_index = track_index
        self.selected_clip_index = clip_index
        self._refresh_timeline()
        self.engine.set_tracks(self.tracks)

    def _refresh_timeline(self):
        self.timeline.set_data(
            self.tracks,
            (self.selected_index, self.selected_clip_index),
            self.playhead
        )

    def _split_clip(self):
        track, clip = self._selected_clip()
        if clip is None:
            QMessageBox.information(self, "Split Clip", "Select a clip in the timeline first.")
            return
        offset = self.playhead - clip.start
        if offset <= 0.02 or offset >= clip.duration - 0.02:
            QMessageBox.information(self, "Split Clip", "Move the playhead inside the selected clip before splitting.")
            return
        split_frame = int(offset * clip.sample_rate)
        left_audio = clip.audio[:split_frame].copy()
        right_audio = clip.audio[split_frame:].copy()
        clip.audio = left_audio
        clip.refresh_waveform()
        right_clip = AudioClip(self.playhead, right_audio, clip.sample_rate)
        track.clips.insert(self.selected_clip_index + 1, right_clip)
        self.selected_clip_index += 1
        self.engine.set_tracks(self.tracks)
        self._refresh_timeline()
        self.status_label.setText("Clip split at playhead.")

    def _trim_left(self):
        track, clip = self._selected_clip()
        if clip is None:
            return
        offset = self.playhead - clip.start
        if offset <= 0.02 or offset >= clip.duration:
            QMessageBox.information(self, "Trim Left", "Place the playhead inside the selected clip.")
            return
        cut = int(offset * clip.sample_rate)
        clip.audio = clip.audio[cut:].copy()
        clip.refresh_waveform()
        clip.start = self.playhead
        self.engine.set_tracks(self.tracks)
        self._refresh_timeline()
        self.status_label.setText("Removed the part before the playhead.")

    def _trim_right(self):
        track, clip = self._selected_clip()
        if clip is None:
            return
        offset = self.playhead - clip.start
        if offset <= 0.02 or offset >= clip.duration:
            QMessageBox.information(self, "Trim Right", "Place the playhead inside the selected clip.")
            return
        keep = int(offset * clip.sample_rate)
        clip.audio = clip.audio[:keep].copy()
        clip.refresh_waveform()
        self.engine.set_tracks(self.tracks)
        self._refresh_timeline()
        self.status_label.setText("Removed the part after the playhead.")

    def _join_clips(self):
        track, clip = self._selected_clip()
        if clip is None:
            return
        clips = track.clips
        ci = self.selected_clip_index
        if ci + 1 >= len(clips):
            QMessageBox.information(self, "Join Clips", "Select a clip that has a following clip on the same track.")
            return
        next_clip = clips[ci + 1]
        if abs(clip.end - next_clip.start) > 0.05:
            QMessageBox.information(self, "Join Clips", "The two clips must be adjacent on the timeline. Drag them together first.")
            return
        if clip.sample_rate != next_clip.sample_rate:
            QMessageBox.warning(self, "Join Clips", "The clips must have the same sample rate.")
            return
        if clip.audio.ndim != next_clip.audio.ndim or (clip.audio.ndim == 2 and clip.audio.shape[1] != next_clip.audio.shape[1]):
            QMessageBox.warning(self, "Join Clips", "The clips must have the same channel layout.")
            return
        clip.audio = np.concatenate((clip.audio, next_clip.audio), axis=0)
        clip.refresh_waveform()
        clips.pop(ci + 1)
        self.engine.set_tracks(self.tracks)
        self._refresh_timeline()
        self.status_label.setText("Adjacent clips joined.")

    def _delete_clip(self):
        track, clip = self._selected_clip()
        if clip is None:
            return
        track.clips.pop(self.selected_clip_index)
        if track.clips:
            self.selected_clip_index = min(self.selected_clip_index, len(track.clips) - 1)
        else:
            self.selected_clip_index = -1
        self.engine.set_tracks(self.tracks)
        self._refresh_timeline()
        self.status_label.setText("Clip deleted from timeline. Original track remains loaded.")

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #0f172a; color: #e2e8f0; }
            QGroupBox {
                border: 1px solid #334155; border-radius: 8px;
                margin-top: 10px; padding: 10px; font-weight: 600;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QPushButton {
                background: #1e293b; border: 1px solid #475569;
                border-radius: 6px; padding: 8px 10px;
            }
            QPushButton:hover { background: #334155; }
            QListWidget { background: #111827; border: 1px solid #334155; }
            QListWidget::item { padding: 8px; }
            QListWidget::item:selected { background: #075985; }
            QSlider::groove:horizontal { height: 5px; background: #334155; }
            QSlider::handle:horizontal {
                background: #38bdf8; width: 14px; margin: -5px 0; border-radius: 7px;
            }
            QComboBox { background: #1e293b; padding: 5px; border: 1px solid #475569; }
            QProgressBar {
                border: 1px solid #475569; border-radius: 4px;
                text-align: center; background: #111827; height: 12px;
            }
            QProgressBar::chunk { background: #38bdf8; }
        """)

    def _add_audio(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Choose audio files", "",
            "Audio files (*.wav *.mp3 *.flac *.ogg *.aiff *.aif);;All files (*.*)"
        )
        if not paths:
            return

        added = 0
        for path in paths:
            try:
                data, sr = sf.read(path, dtype="float32", always_2d=False)
                if data.size == 0:
                    continue
                track = AudioTrack(
                    name=path.split("/")[-1].split("\\")[-1],
                    path=path,
                    audio=data,
                    sample_rate=sr
                )
                self.tracks.append(track)
                added += 1
            except Exception as exc:
                QMessageBox.warning(self, "Could not open audio", f"Could not read this audio file.\n\nFile: {path}\n\nDetails: {exc}\n\nFor MP3 support, update SoundFile with: py -m pip install --upgrade soundfile")

        self.engine.set_tracks(self.tracks)
        if added:
            self._refresh_all()
            if self.selected_index < 0:
                self.track_list.setCurrentRow(0)
            self.status_label.setText(f"Loaded {added} audio file(s).")
            self._refresh_timeline()

    def _remove_track(self):
        row = self.selected_index
        if row < 0 or row >= len(self.tracks):
            return
        self.tracks.pop(row)
        self.engine.set_tracks(self.tracks)
        self.selected_index = -1
        self._refresh_all()
        if self.tracks:
            self.track_list.setCurrentRow(min(row, len(self.tracks) - 1))
        else:
            self._load_controls(None)

    def _select_track(self, row):
        self.selected_index = row
        track = self.tracks[row] if 0 <= row < len(self.tracks) else None
        self.selected_clip_index = 0 if track and track.clips else -1
        self._load_controls(track)
        self.radar.set_data(self.tracks, self.selected_index)
        self._refresh_timeline()

    def _load_controls(self, track):
        widgets = [
            self.gain_slider, self.gain_spin,
            self.pan_slider, self.pan_spin,
            self.depth_slider, self.depth_spin,
            self.mute_check, self.solo_check
        ]
        for w in widgets:
            w.blockSignals(True)
            w.setEnabled(track is not None)

        if track is None:
            self.track_name_label.setText("No track selected")
            self.gain_slider.setValue(0)
            self.gain_spin.setValue(0.0)
            self.pan_slider.setValue(0)
            self.pan_spin.setValue(0)
            self.depth_slider.setValue(0)
            self.depth_spin.setValue(0)
            self.mute_check.setChecked(False)
            self.solo_check.setChecked(False)
        else:
            self.track_name_label.setText(track.name)
            self.gain_slider.setValue(round(track.gain_db * 10))
            self.gain_spin.setValue(track.gain_db)
            self.pan_slider.setValue(round(track.pan * 100))
            self.pan_spin.setValue(track.pan * 100)
            self.depth_slider.setValue(round(track.depth * 100))
            self.depth_spin.setValue(track.depth * 100)
            self.mute_check.setChecked(track.muted)
            self.solo_check.setChecked(track.solo)

        for w in widgets:
            w.blockSignals(False)
        depth_enabled = (track is not None and self.view_combo.currentText() == "Surround")
        self.depth_slider.setEnabled(depth_enabled)
        self.depth_spin.setEnabled(depth_enabled)
        self._update_control_labels()

    def _current_track(self):
        if 0 <= self.selected_index < len(self.tracks):
            return self.tracks[self.selected_index]
        return None

    def _gain_changed(self, value):
        track = self._current_track()
        if track:
            track.gain_db = value / 10.0
            self.gain_spin.blockSignals(True)
            self.gain_spin.setValue(track.gain_db)
            self.gain_spin.blockSignals(False)
            self._update_control_labels()
            self.radar.update()

    def _gain_spin_changed(self, value):
        track = self._current_track()
        if track:
            track.gain_db = value
            self.gain_slider.blockSignals(True)
            self.gain_slider.setValue(round(value * 10))
            self.gain_slider.blockSignals(False)
            self._update_control_labels()
            self.radar.update()

    def _pan_changed(self, value):
        track = self._current_track()
        if track:
            track.pan = value / 100.0
            self.pan_spin.blockSignals(True)
            self.pan_spin.setValue(value)
            self.pan_spin.blockSignals(False)
            self._update_control_labels()
            self.radar.update()

    def _pan_spin_changed(self, value):
        track = self._current_track()
        if track:
            track.pan = value / 100.0
            self.pan_slider.blockSignals(True)
            self.pan_slider.setValue(round(value))
            self.pan_slider.blockSignals(False)
            self._update_control_labels()
            self.radar.update()

    def _depth_changed(self, value):
        track = self._current_track()
        if track:
            track.depth = value / 100.0
            self.depth_spin.blockSignals(True)
            self.depth_spin.setValue(value)
            self.depth_spin.blockSignals(False)
            self._update_control_labels()
            self.radar.update()

    def _depth_spin_changed(self, value):
        track = self._current_track()
        if track:
            track.depth = value / 100.0
            self.depth_slider.blockSignals(True)
            self.depth_slider.setValue(round(value))
            self.depth_slider.blockSignals(False)
            self._update_control_labels()
            self.radar.update()

    def _mute_changed(self, state):
        track = self._current_track()
        if track:
            track.muted = state == Qt.CheckState.Checked.value

    def _solo_changed(self, state):
        track = self._current_track()
        if track:
            track.solo = state == Qt.CheckState.Checked.value

    def _update_control_labels(self):
        track = self._current_track()
        if not track:
            self.gain_value.setText("—")
            self.pan_value.setText("—")
            self.depth_value.setText("—")
            return
        self.gain_value.setText(f"{track.gain_db:.1f} dB")
        if abs(track.pan) < 0.01:
            pan_text = "Center"
        elif track.pan < 0:
            pan_text = f"{abs(track.pan) * 100:.0f}% L"
        else:
            pan_text = f"{track.pan * 100:.0f}% R"
        self.pan_value.setText(pan_text)

        if abs(track.depth) < 0.01:
            depth_text = "Center"
        elif track.depth < 0:
            depth_text = f"{abs(track.depth) * 100:.0f}% Front"
        else:
            depth_text = f"{track.depth * 100:.0f}% Back"
        self.depth_value.setText(depth_text)

    def _drag_position(self, index, pan, depth):
        if not (0 <= index < len(self.tracks)):
            return
        track = self.tracks[index]
        track.pan = pan
        track.depth = depth
        if index == self.selected_index:
            self._load_controls(track)
        self.radar.set_data(self.tracks, self.selected_index)

    def _change_view(self, mode):
        self.radar.set_view_mode(mode)
        self.engine.use_depth = (mode == "Surround")
        self.depth_slider.setEnabled(mode == "Surround" and self._current_track() is not None)
        self.depth_spin.setEnabled(mode == "Surround" and self._current_track() is not None)
        self.radar.update()

    def _refresh_all(self):
        self.track_list.blockSignals(True)
        self.track_list.clear()
        for track in self.tracks:
            item = QListWidgetItem(track.name)
            self.track_list.addItem(item)
        self.track_list.blockSignals(False)
        self.radar.set_data(self.tracks, self.selected_index)
        self.engine.set_tracks(self.tracks)
        self._refresh_timeline()

    def _play(self):
        try:
            self.engine.set_tracks(self.tracks)
            self.engine.start(self.playhead)
            self.status_label.setText("Playing timeline — all unmuted clips are being mixed.")
        except Exception as exc:
            QMessageBox.critical(
                self, "Playback error",
                f"Could not start audio playback.\n\n{exc}\n\n"
                "Check that an audio output device is connected."
            )

    def _stop(self):
        self.engine.stop()
        self.playhead = self.engine.position / SAMPLE_RATE
        self._refresh_timeline()
        self.status_label.setText("Stopped.")

    @staticmethod
    def _dbfs(value):
        if value <= 1e-8:
            return "-∞"
        return f"{20.0 * math.log10(value):.1f}"

    def _update_meters(self):
        peak = self.engine.last_peak
        rms = self.engine.last_rms
        if self.engine.playing:
            self.playhead = self.engine.position / SAMPLE_RATE
            self._refresh_timeline()
        peak_db = self._dbfs(peak)
        rms_db = self._dbfs(rms)
        self.peak_label.setText(f"{peak_db} dBFS")
        self.rms_label.setText(f"{rms_db} dBFS")

        peak_value = 0 if peak <= 1e-8 else max(0, min(80, int(float(peak_db) + 80)))
        rms_value = 0 if rms <= 1e-8 else max(0, min(80, int(float(rms_db) + 80)))
        self.peak_bar.setValue(peak_value)
        self.rms_bar.setValue(rms_value)

        if not self.engine.playing and self.status_label.text().startswith("Playing"):
            self.status_label.setText("Playback finished.")

    def closeEvent(self, event):
        self.engine.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()