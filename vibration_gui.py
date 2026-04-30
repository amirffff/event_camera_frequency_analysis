"""
vibration_gui.py
================

Single-window Qt GUI that combines the three views from
``Frequecny_detection_base.py`` (Vibration estimation, Event Frame, real-time
plot) and adds optional motor-driver control (axis 1 + axis 2 + scanner
commands) using ``motor_driver.py``.

Run with:
    py vibration_gui.py

This file does NOT modify any existing module. It re-uses the same
algorithms (FrequencyMapAsyncAlgorithm, PeriodicFrameGenerationAlgorithm,
DBSCAN clustering) but renders frames in Qt instead of MTWindow / cv2 /
a separate pyqtgraph window.
"""

from __future__ import annotations

import os
import sys
import math
import queue
import traceback
from collections import deque
from typing import Optional, List, Tuple

import numpy as np
import cv2
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore, QtGui
from sklearn.cluster import DBSCAN

from metavision_core.event_io import EventsIterator, LiveReplayEventsIterator, is_live_camera
from metavision_sdk_analytics import FrequencyMapAsyncAlgorithm, HeatMapFrameGeneratorAlgorithm
from metavision_sdk_ui import EventLoop
from metavision_sdk_core import PeriodicFrameGenerationAlgorithm, ColorPalette

import camera_biases as _cb
from camera_biases import setup_camera_with_all_settings
from aid_tools import set_high_priority, LatencyTracker
from motor_driver import Controller, MotorControl


# =============================================================================
# Configuration constants (kept in sync with Frequecny_detection_base.py)
# =============================================================================

EVENT_FILE_PATH = ""        # "" = live camera
PROCESS_FROM = 0
PROCESS_TO = None

DELTA_T = 5e3

MIN_FREQ = 40
MAX_FREQ = 150.0
FILTER_LENGTH = 6
MAX_PERIOD_DIFF = 1500
UPDATE_FREQ_HZ = 10
FREQ_PRECISION_HZ = 1.0
MIN_PIXEL_COUNT = 25

CLUSTER_THRESHOLD = 0
CLUSTER_EPS = 50
CLUSTER_MIN_SAMPLES = 20

OUT_VIDEO = ""
REPLAY_FACTOR = 1.0

ENABLE_LATENCY = True
PLOT_LATENCY = False  # plotting after exit doesn't fit in a GUI

WINDOW_NAME = "Vibration estimation"
WINDOW_NAME_1 = "Event Frame"

APPLY_BIASES_ON_LIVE_CAMERA = False

ENABLE_REALTIME_PLOT = True
PLOT_BUFFER_SIZE = 100
PLOT_UPDATE_INTERVAL = 6
MAX_TRACKED_OBJECTS = 3

# Motor defaults (from motor_driver.Controller defaults)
DEFAULT_MOTOR_HOST = "192.168.10.120"
DEFAULT_MOTOR_PORT = 4949

# Speed used by the jog buttons (deg/s)
JOG_SPEED = 5.0

# CAPTURE branding logo (resolved relative to this file)
LOGO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "Screenshot 2026-04-28 235841.png")


# =============================================================================
# Futuristic dark/cyan theme matching CAPTURE branding
# =============================================================================

CLR_BG          = "#06101c"
CLR_BG_2        = "#0b1a2c"
CLR_PANEL       = "#0f223a"
CLR_PANEL_LIGHT = "#16314f"
CLR_BORDER      = "#1d3a5e"
CLR_ACCENT      = "#00d4ff"
CLR_ACCENT_DIM  = "#0094bf"
CLR_ACCENT_GLOW = "#5eecff"
CLR_TEXT        = "#e6f4ff"
CLR_TEXT_DIM    = "#9fb8cf"
CLR_OK          = "#27e08a"
CLR_WARN        = "#ffb648"
CLR_ERR         = "#ff506e"

STYLESHEET = f"""
* {{
    color: {CLR_TEXT};
    font-family: "Segoe UI", "Roboto", sans-serif;
    font-size: 10pt;
    selection-background-color: {CLR_ACCENT_DIM};
    selection-color: #ffffff;
}}
QMainWindow, QWidget {{
    background-color: {CLR_BG};
}}
QToolBar {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {CLR_BG_2}, stop:1 {CLR_PANEL});
    border-bottom: 1px solid {CLR_ACCENT_DIM};
    spacing: 6px;
    padding: 4px;
}}
QToolBar QToolButton {{
    color: {CLR_TEXT};
    background: transparent;
    border: 1px solid transparent;
    padding: 4px 12px;
    border-radius: 4px;
    font-weight: 600;
    letter-spacing: 0.5px;
}}
QToolBar QToolButton:hover {{
    border: 1px solid {CLR_ACCENT};
    background: rgba(0, 212, 255, 0.10);
    color: {CLR_ACCENT_GLOW};
}}
QToolBar QToolButton:checked, QToolBar QToolButton:pressed {{
    background: rgba(0, 212, 255, 0.22);
    border: 1px solid {CLR_ACCENT};
}}
QToolBar QToolButton:disabled {{
    color: {CLR_TEXT_DIM};
}}
QStatusBar {{
    background: {CLR_BG_2};
    color: {CLR_TEXT_DIM};
    border-top: 1px solid {CLR_BORDER};
}}
QStatusBar QLabel {{ padding: 0 8px; }}

QGroupBox {{
    background: {CLR_PANEL};
    border: 1px solid {CLR_BORDER};
    border-radius: 8px;
    margin-top: 14px;
    padding: 10px;
    font-weight: 700;
    color: {CLR_ACCENT};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 8px;
    color: {CLR_ACCENT_GLOW};
    background-color: {CLR_BG};
    border: 1px solid {CLR_ACCENT_DIM};
    border-radius: 4px;
    text-transform: uppercase;
    letter-spacing: 1px;
}}

QLabel {{ color: {CLR_TEXT}; }}

QPushButton {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {CLR_PANEL_LIGHT}, stop:1 {CLR_PANEL});
    color: {CLR_TEXT};
    border: 1px solid {CLR_BORDER};
    border-radius: 6px;
    padding: 6px 14px;
    font-weight: 600;
}}
QPushButton:hover {{
    border: 1px solid {CLR_ACCENT};
    color: {CLR_ACCENT_GLOW};
}}
QPushButton:pressed {{
    background: rgba(0, 212, 255, 0.22);
}}
QPushButton:disabled {{
    color: {CLR_TEXT_DIM};
    background: {CLR_BG_2};
    border: 1px solid {CLR_BG_2};
}}

QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {CLR_BG_2};
    color: {CLR_TEXT};
    border: 1px solid {CLR_BORDER};
    border-radius: 4px;
    padding: 4px 6px;
    selection-background-color: {CLR_ACCENT_DIM};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPlainTextEdit:focus {{
    border: 1px solid {CLR_ACCENT};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    background: {CLR_PANEL};
    border: 1px solid {CLR_BORDER};
    width: 14px;
}}
QComboBox QAbstractItemView {{
    background: {CLR_PANEL};
    color: {CLR_TEXT};
    selection-background-color: {CLR_ACCENT_DIM};
    border: 1px solid {CLR_BORDER};
}}

QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px;
    border-radius: 3px;
    border: 1px solid {CLR_BORDER};
    background: {CLR_BG_2};
}}
QCheckBox::indicator:hover {{ border: 1px solid {CLR_ACCENT}; }}
QCheckBox::indicator:checked {{
    background: {CLR_ACCENT};
    border: 1px solid {CLR_ACCENT};
}}

QTabWidget::pane {{
    border: 1px solid {CLR_BORDER};
    border-radius: 6px;
    top: -1px;
    background: {CLR_PANEL};
}}
QTabBar::tab {{
    background: {CLR_BG_2};
    color: {CLR_TEXT_DIM};
    padding: 6px 16px;
    margin-right: 2px;
    border: 1px solid {CLR_BORDER};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
    letter-spacing: 0.5px;
}}
QTabBar::tab:selected {{
    background: {CLR_PANEL};
    color: {CLR_ACCENT_GLOW};
    border: 1px solid {CLR_ACCENT_DIM};
    border-bottom: none;
}}
QTabBar::tab:hover {{ color: {CLR_ACCENT}; }}

QDockWidget {{
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
    color: {CLR_ACCENT_GLOW};
}}
QDockWidget::title {{
    text-align: left;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {CLR_PANEL}, stop:1 {CLR_BG_2});
    padding: 6px 12px;
    border-bottom: 1px solid {CLR_ACCENT_DIM};
    letter-spacing: 1px;
    text-transform: uppercase;
    font-weight: 700;
}}

QSplitter::handle {{ background: {CLR_BORDER}; }}
QSplitter::handle:horizontal {{ width: 3px; }}
QSplitter::handle:vertical   {{ height: 3px; }}
QSplitter::handle:hover {{ background: {CLR_ACCENT}; }}

QScrollBar:vertical {{
    background: {CLR_BG_2}; width: 10px; border: none;
}}
QScrollBar::handle:vertical {{
    background: {CLR_BORDER}; border-radius: 4px; min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{ background: {CLR_ACCENT_DIM}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ background: none; height: 0; }}

QToolTip {{
    background-color: {CLR_BG_2};
    color: {CLR_ACCENT_GLOW};
    border: 1px solid {CLR_ACCENT_DIM};
    padding: 6px 8px;
}}
"""


# =============================================================================
# Image rendering widget
# =============================================================================

class ImageView(QtWidgets.QLabel):
    """Fast BGR-image viewer.

    Stores the latest numpy frame and converts it to a ``QImage`` via
    ``Format_BGR888`` (no manual color conversion). The image is scaled to
    the widget size while preserving aspect ratio.
    """

    def __init__(self, placeholder: str = "", parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setStyleSheet(
            f"background-color: {CLR_BG}; color: {CLR_TEXT_DIM};"
            f"border: 1px solid {CLR_BORDER}; border-radius: 6px;"
        )
        self.setScaledContents(False)
        self._frame: Optional[np.ndarray] = None
        self._placeholder = placeholder
        if placeholder:
            self.setText(placeholder)

    @QtCore.pyqtSlot(np.ndarray)
    def update_frame(self, img: np.ndarray) -> None:
        """Receive a BGR numpy frame from a worker thread."""
        if img is None or img.size == 0:
            return
        self._frame = img
        self._render()

    def _render(self) -> None:
        if self._frame is None:
            return
        img = self._frame
        if img.ndim == 2:
            h, w = img.shape
            stride = img.strides[0]
            qimg = QtGui.QImage(img.data, w, h, stride, QtGui.QImage.Format_Grayscale8)
        else:
            h, w, _ = img.shape
            stride = img.strides[0]
            qimg = QtGui.QImage(img.data, w, h, stride, QtGui.QImage.Format_BGR888)
        pix = QtGui.QPixmap.fromImage(qimg)
        if pix.isNull():
            return
        scaled = pix.scaled(
            self.size(),
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.FastTransformation,
        )
        self.setPixmap(scaled)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._render()

    def clear_view(self) -> None:
        self._frame = None
        self.clear()
        if self._placeholder:
            self.setText(self._placeholder)


# =============================================================================
# Real-time plot panel (pyqtgraph)
# =============================================================================

class PlotPanel(pg.GraphicsLayoutWidget):
    """Embedded pyqtgraph panel — same plots/curves as ``RealtimeObjectPlotter``."""

    def __init__(self, buffer_size: int = PLOT_BUFFER_SIZE,
                 image_center: Tuple[int, int] = (0, 0),
                 max_objects: int = MAX_TRACKED_OBJECTS,
                 update_interval: int = PLOT_UPDATE_INTERVAL,
                 parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent=parent, title="Real-Time Object Tracking")
        pg.setConfigOptions(antialias=False, useOpenGL=True)

        self.buffer_size = buffer_size
        self.cx_img, self.cy_img = image_center
        self.max_objects = max_objects
        self.update_interval = update_interval
        self.callback_count = 0

        self.time_buffer: deque = deque(maxlen=buffer_size)
        self.num_objects_buffer: deque = deque(maxlen=buffer_size)
        self.num_pixels_buffer: deque = deque(maxlen=buffer_size)

        self.object_buffers: List[dict] = []
        for _ in range(max_objects):
            self.object_buffers.append({
                'cx': deque(maxlen=buffer_size),
                'cy': deque(maxlen=buffer_size),
                'area': deque(maxlen=buffer_size),
                'dist_from_center': deque(maxlen=buffer_size),
                'num_pixels': deque(maxlen=buffer_size),
                'freq': deque(maxlen=buffer_size),
            })

        self.colors = [(255, 100, 100), (100, 255, 100), (100, 100, 255)]
        self._setup_plots()

    def set_image_center(self, cx: int, cy: int) -> None:
        self.cx_img, self.cy_img = cx, cy

    def _setup_plots(self) -> None:
        self.plot_num_obj = self.addPlot(title="Number of Objects")
        self.plot_num_obj.setLabel('left', 'Count')
        self.plot_num_obj.setLabel('bottom', 'Time (s)')
        self.plot_num_obj.showGrid(x=True, y=True, alpha=0.3)
        self.curve_num_obj = self.plot_num_obj.plot(pen=pg.mkPen('y', width=2))

        self.plot_dist = self.addPlot(title="Distance from Center (px)")
        self.plot_dist.setLabel('left', 'Distance')
        self.plot_dist.setLabel('bottom', 'Time (s)')
        self.plot_dist.showGrid(x=True, y=True, alpha=0.3)
        self.plot_dist.addLegend()
        self.curves_dist = []
        for i in range(self.max_objects):
            curve = self.plot_dist.plot(pen=pg.mkPen(self.colors[i], width=2), name=f"Obj {i}")
            self.curves_dist.append(curve)

        self.nextRow()

        self.plot_cx = self.addPlot(title="Centroid X (px)")
        self.plot_cx.setLabel('left', 'X')
        self.plot_cx.setLabel('bottom', 'Time (s)')
        self.plot_cx.showGrid(x=True, y=True, alpha=0.3)
        self.curves_cx = []
        for i in range(self.max_objects):
            curve = self.plot_cx.plot(pen=pg.mkPen(self.colors[i], width=2))
            self.curves_cx.append(curve)

        self.plot_cy = self.addPlot(title="Centroid Y (px)")
        self.plot_cy.setLabel('left', 'Y')
        self.plot_cy.setLabel('bottom', 'Time (s)')
        self.plot_cy.showGrid(x=True, y=True, alpha=0.3)
        self.curves_cy = []
        for i in range(self.max_objects):
            curve = self.plot_cy.plot(pen=pg.mkPen(self.colors[i], width=2))
            self.curves_cy.append(curve)

        self.nextRow()

        self.plot_area = self.addPlot(title="Box Area (px^2)")
        self.plot_area.setLabel('left', 'Area')
        self.plot_area.setLabel('bottom', 'Time (s)')
        self.plot_area.showGrid(x=True, y=True, alpha=0.3)
        self.curves_area = []
        for i in range(self.max_objects):
            curve = self.plot_area.plot(pen=pg.mkPen(self.colors[i], width=2))
            self.curves_area.append(curve)

        self.plot_num_pixels = self.addPlot(title="Number of Pixels")
        self.plot_num_pixels.setLabel('left', 'Number of Pixels')
        self.plot_num_pixels.setLabel('bottom', 'Time (s)')
        self.plot_num_pixels.showGrid(x=True, y=True, alpha=0.3)
        self.curves_num_pixels = []
        for i in range(self.max_objects):
            curve = self.plot_num_pixels.plot(pen=pg.mkPen(self.colors[i], width=2))
            self.curves_num_pixels.append(curve)

        self.nextRow()

        # Dominant frequency per object spans the full row
        self.plot_freq = self.addPlot(title="Dominant Frequency (Hz)", colspan=2)
        self.plot_freq.setLabel('left', 'Hz')
        self.plot_freq.setLabel('bottom', 'Time (s)')
        self.plot_freq.showGrid(x=True, y=True, alpha=0.3)
        self.plot_freq.addLegend()
        self.curves_freq = []
        for i in range(self.max_objects):
            curve = self.plot_freq.plot(
                pen=pg.mkPen(self.colors[i], width=2),
                symbol='o', symbolSize=4,
                symbolBrush=self.colors[i],
                name=f"Obj {i + 1}",
            )
            self.curves_freq.append(curve)

    @QtCore.pyqtSlot(int, list, list, list)
    def update_data(self, ts_us: int, boxes: list, num_pixels: list,
                    dominant_freqs: list) -> None:
        self.callback_count += 1
        ts_sec = ts_us / 1_000_000.0

        self.time_buffer.append(ts_sec)
        self.num_objects_buffer.append(len(boxes))
        self.num_pixels_buffer.append(len(num_pixels))

        if boxes:
            sorted_idx = []
            for j, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                dist = np.sqrt((cx - self.cx_img) ** 2 + (cy - self.cy_img) ** 2)
                sorted_idx.append((dist, j))
            sorted_idx.sort(key=lambda x: x[0])
            order = [j for _, j in sorted_idx]
            boxes = [boxes[j] for j in order]
            num_pixels = [num_pixels[j] if j < len(num_pixels) else np.nan for j in order]
            dominant_freqs = [dominant_freqs[j] if j < len(dominant_freqs) else np.nan for j in order]

        for i in range(self.max_objects):
            buf = self.object_buffers[i]
            if i < len(boxes):
                x1, y1, x2, y2 = boxes[i]
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                w = x2 - x1
                h = y2 - y1
                area = w * h
                dist = np.sqrt((cx - self.cx_img) ** 2 + (cy - self.cy_img) ** 2)
                buf['cx'].append(cx)
                buf['cy'].append(cy)
                buf['area'].append(area)
                buf['dist_from_center'].append(dist)
                buf['num_pixels'].append(num_pixels[i])
                buf['freq'].append(dominant_freqs[i] if i < len(dominant_freqs) else np.nan)
            else:
                buf['cx'].append(np.nan)
                buf['cy'].append(np.nan)
                buf['area'].append(np.nan)
                buf['dist_from_center'].append(np.nan)
                buf['num_pixels'].append(np.nan)
                buf['freq'].append(np.nan)

        if self.callback_count % self.update_interval == 0:
            self._refresh_plots()

    def _refresh_plots(self) -> None:
        t = np.array(self.time_buffer)
        if len(t) == 0:
            return
        self.curve_num_obj.setData(t, np.array(self.num_objects_buffer))
        for i in range(self.max_objects):
            buf = self.object_buffers[i]
            self.curves_dist[i].setData(t, np.array(buf['dist_from_center']))
            self.curves_cx[i].setData(t, np.array(buf['cx']))
            self.curves_cy[i].setData(t, np.array(buf['cy']))
            self.curves_area[i].setData(t, np.array(buf['area']))
            self.curves_num_pixels[i].setData(t, np.array(buf['num_pixels']))
            self.curves_freq[i].setData(t, np.array(buf['freq']))

    def reset_buffers(self) -> None:
        self.time_buffer.clear()
        self.num_objects_buffer.clear()
        self.num_pixels_buffer.clear()
        for buf in self.object_buffers:
            for q in buf.values():
                q.clear()
        self.callback_count = 0
        # Force-clear curves so the new run does not visually inherit old data
        empty = np.array([])
        self.curve_num_obj.setData(empty, empty)
        for i in range(self.max_objects):
            self.curves_dist[i].setData(empty, empty)
            self.curves_cx[i].setData(empty, empty)
            self.curves_cy[i].setData(empty, empty)
            self.curves_area[i].setData(empty, empty)
            self.curves_num_pixels[i].setData(empty, empty)
            self.curves_freq[i].setData(empty, empty)


# =============================================================================
# Event-camera worker thread
# =============================================================================

class EventWorker(QtCore.QThread):
    """Runs the Metavision processing loop and emits frames as Qt signals."""

    # img, ts_us, boxes, num_pixels, dominant_freqs (Hz)
    vibration_ready = QtCore.pyqtSignal(np.ndarray, int, list, list, list)
    event_frame_ready = QtCore.pyqtSignal(np.ndarray)
    sensor_size_ready = QtCore.pyqtSignal(int, int)  # width, height
    status = QtCore.pyqtSignal(str)
    error = QtCore.pyqtSignal(str)
    finished_ok = QtCore.pyqtSignal()

    def __init__(self, file_path: str = EVENT_FILE_PATH,
                 apply_biases: bool = APPLY_BIASES_ON_LIVE_CAMERA,
                 enable_latency: bool = ENABLE_LATENCY,
                 parent: Optional[QtCore.QObject] = None):
        super().__init__(parent)
        self._file_path = file_path
        self._apply_biases = apply_biases
        self._enable_latency = enable_latency
        self._stop = False

    def request_stop(self) -> None:
        self._stop = True

    def run(self) -> None:  # noqa: C901 (mirrors original main pipeline)
        try:
            latency_tracker = LatencyTracker(plot_on_exit=False) if self._enable_latency else None

            if PROCESS_TO is not None and PROCESS_FROM > PROCESS_TO:
                self.error.emit(f"Invalid time interval: [{PROCESS_FROM}, {PROCESS_TO}]")
                return

            device = None
            if self._apply_biases and self._file_path == "":
                device = setup_camera_with_all_settings()
                mv_iterator = EventsIterator(
                    input_path=device,
                    start_ts=PROCESS_FROM,
                    max_duration=PROCESS_TO - PROCESS_FROM if PROCESS_TO else None,
                    delta_t=DELTA_T,
                )
            else:
                mv_iterator = EventsIterator(
                    input_path=self._file_path,
                    start_ts=PROCESS_FROM,
                    max_duration=PROCESS_TO - PROCESS_FROM if PROCESS_TO else None,
                    delta_t=DELTA_T,
                )

            if REPLAY_FACTOR > 0 and not is_live_camera(self._file_path):
                mv_iterator = LiveReplayEventsIterator(mv_iterator, replay_factor=REPLAY_FACTOR)

            height, width = mv_iterator.get_size()
            self.sensor_size_ready.emit(width, height)

            frequency_algo = FrequencyMapAsyncAlgorithm(
                width=width,
                height=height,
                filter_length=FILTER_LENGTH,
                min_freq=MIN_FREQ,
                max_freq=MAX_FREQ,
                diff_thresh_us=MAX_PERIOD_DIFF,
            )
            frequency_algo.update_frequency = UPDATE_FREQ_HZ

            heat_map_generator = HeatMapFrameGeneratorAlgorithm(
                min_value=MIN_FREQ,
                max_value=MAX_FREQ,
                value_precision=FREQ_PRECISION_HZ,
                width=width,
                height=height,
                unit_str="Hz",
            )
            output_img = heat_map_generator.get_output_image()

            cx, cy = width // 2, height // 2
            cross_len = 20

            event_frame_gen = PeriodicFrameGenerationAlgorithm(
                sensor_width=width,
                sensor_height=height,
                fps=25,
                palette=ColorPalette.Dark,
            )

            def freq_map_cb(ts: int, freq_map: np.ndarray) -> None:
                if latency_tracker:
                    latency_tracker.start_iteration()
                heat_map_generator.generate_bgr_heat_map(freq_map, output_img)

                cv2.line(output_img, (cx - cross_len, cy), (cx + cross_len, cy), (0, 0, 255), 2)
                cv2.line(output_img, (cx, cy - cross_len), (cx, cy + cross_len), (0, 0, 255), 2)

                binary_map = (freq_map > CLUSTER_THRESHOLD).astype(np.uint8)
                coords_yx = np.argwhere(binary_map)
                boxes: List[Tuple[int, int, int, int]] = []
                num_pixels: List[int] = []
                dominant_freqs: List[float] = []
                if len(coords_yx) > 0:
                    model = DBSCAN(eps=CLUSTER_EPS, min_samples=CLUSTER_MIN_SAMPLES)
                    labels = model.fit_predict(coords_yx)
                    for lab in np.unique(labels):
                        if lab == -1:
                            continue
                        mask = (labels == lab)
                        cluster_points = coords_yx[mask]
                        x1, x2 = int(np.min(cluster_points[:, 1])), int(np.max(cluster_points[:, 1]))
                        y1, y2 = int(np.min(cluster_points[:, 0])), int(np.max(cluster_points[:, 0]))
                        if len(cluster_points) > MIN_PIXEL_COUNT:
                            # Dominant frequency = median of non-zero values inside the cluster
                            vals = freq_map[cluster_points[:, 0], cluster_points[:, 1]]
                            vals = vals[vals > 0]
                            dom = float(np.median(vals)) if vals.size > 0 else 0.0
                            boxes.append((x1, y1, x2, y2))
                            num_pixels.append(int(len(cluster_points)))
                            dominant_freqs.append(dom)

                box_colors = [(255, 100, 100), (100, 255, 100), (100, 100, 255)]
                for i, (x1, y1, x2, y2) in enumerate(boxes[:MAX_TRACKED_OBJECTS]):
                    color = box_colors[i % 3]
                    cv2.rectangle(output_img, (x1, y1), (x2, y2), color, 2)
                    cx_box, cy_box = (x1 + x2) // 2, (y1 + y2) // 2
                    cv2.circle(output_img, (cx_box, cy_box), 4, color, -1)

                    # Frequency label above each box
                    if i < len(dominant_freqs):
                        label = f"OBJ{i + 1}: {dominant_freqs[i]:.1f} Hz"
                        (tw, th), _ = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                        ly = max(th + 6, y1 - 6)
                        cv2.rectangle(output_img,
                                      (x1, ly - th - 6),
                                      (x1 + tw + 8, ly + 2),
                                      (0, 0, 0), -1)
                        cv2.putText(output_img, label, (x1 + 4, ly - 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                    color, 1, cv2.LINE_AA)

                self.vibration_ready.emit(
                    output_img.copy(), int(ts),
                    list(boxes), list(num_pixels), list(dominant_freqs)
                )

                if latency_tracker:
                    latency_tracker.end_iteration()

            def on_cd_frame_cb(ts: int, cd_frame: np.ndarray) -> None:
                self.event_frame_ready.emit(cd_frame.copy())

            frequency_algo.set_output_callback(freq_map_cb)
            event_frame_gen.set_output_callback(on_cd_frame_cb)

            self.status.emit("Camera processing started")
            for evs in mv_iterator:
                if self._stop:
                    break
                EventLoop.poll_and_dispatch()
                frequency_algo.process_events(evs)
                event_frame_gen.process_events(evs)

            self.status.emit("Camera processing stopped")
            self.finished_ok.emit()

        except Exception as exc:  # noqa: BLE001
            self.error.emit(f"{exc}\n{traceback.format_exc()}")


# =============================================================================
# Motor worker thread
# =============================================================================

class MotorWorker(QtCore.QThread):
    """Owns the TCP socket; executes motor commands serially off the UI thread."""

    connection_changed = QtCore.pyqtSignal(bool, str)   # connected, message
    result = QtCore.pyqtSignal(str, object)             # name, value
    log = QtCore.pyqtSignal(str)                         # human-readable message
    error = QtCore.pyqtSignal(str)

    def __init__(self, parent: Optional[QtCore.QObject] = None):
        super().__init__(parent)
        self._queue: "queue.Queue" = queue.Queue()
        self._stop = False
        self.controller: Optional[Controller] = None
        self.axis1: Optional[MotorControl] = None
        self.axis2: Optional[MotorControl] = None

    # ------ API used from the UI thread ------

    def submit(self, fn, name: str = "") -> None:
        """Enqueue a callable to be executed on this worker's thread."""
        self._queue.put((fn, name))

    def stop(self) -> None:
        self._stop = True
        self._queue.put((None, None))  # wake the loop

    def request_connect(self, host: str, port: int) -> None:
        self.submit(lambda: self._do_connect(host, port), "connect")

    def request_disconnect(self) -> None:
        self.submit(self._do_disconnect, "disconnect")

    # ------ Internal handlers running on this thread ------

    def _do_connect(self, host: str, port: int) -> None:
        try:
            if self.controller is not None and self.controller.is_connected():
                self.controller.disconnect()
            self.controller = Controller(host=host, port=port)
            ok = self.controller.connect()
            if ok:
                self.axis1 = MotorControl(self.controller, axis_number=1)
                self.axis2 = MotorControl(self.controller, axis_number=2)
                self.connection_changed.emit(True, f"Connected to {host}:{port}")
            else:
                self.controller = None
                self.axis1 = None
                self.axis2 = None
                self.connection_changed.emit(False, f"Failed to connect to {host}:{port}")
        except Exception as exc:  # noqa: BLE001
            self.controller = None
            self.axis1 = None
            self.axis2 = None
            self.connection_changed.emit(False, f"Connect error: {exc}")

    def _do_disconnect(self) -> None:
        try:
            if self.controller is not None:
                self.controller.disconnect()
        except Exception as exc:  # noqa: BLE001
            self.error.emit(f"Disconnect error: {exc}")
        finally:
            self.controller = None
            self.axis1 = None
            self.axis2 = None
            self.connection_changed.emit(False, "Disconnected")

    # ------ Convenience accessors used by the UI panels ------

    def axis(self, axis_number: int) -> Optional[MotorControl]:
        return self.axis1 if axis_number == 1 else self.axis2

    def is_connected(self) -> bool:
        return self.controller is not None and self.controller.is_connected()

    # ------ Thread main loop ------

    def run(self) -> None:
        while not self._stop:
            try:
                fn, name = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if fn is None:
                break
            try:
                value = fn()
                if name:
                    self.result.emit(name, value)
            except Exception as exc:  # noqa: BLE001
                self.error.emit(f"[{name or 'cmd'}] {exc}")


# =============================================================================
# Motor control dock (Connection / Axes / Scanner tabs)
# =============================================================================

class _AxisControls(QtWidgets.QGroupBox):
    """Per-axis control widget with enable/disable + speed/position/accel."""

    def __init__(self, axis_number: int, motor: MotorWorker,
                 parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(f"Axis {axis_number}", parent)
        self.axis_number = axis_number
        self.motor = motor

        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        row = 0
        self.btn_enable = QtWidgets.QPushButton("Enable")
        self.btn_disable = QtWidgets.QPushButton("Disable")
        self.btn_reset = QtWidgets.QPushButton("Reset")
        layout.addWidget(self.btn_enable, row, 0)
        layout.addWidget(self.btn_disable, row, 1)
        layout.addWidget(self.btn_reset, row, 2)

        row += 1
        layout.addWidget(QtWidgets.QLabel("Acceleration"), row, 0)
        self.spin_accel = QtWidgets.QDoubleSpinBox()
        self.spin_accel.setRange(0.0, 1000.0)
        self.spin_accel.setSingleStep(1.0)
        self.spin_accel.setValue(60.0)
        layout.addWidget(self.spin_accel, row, 1)
        self.btn_accel = QtWidgets.QPushButton("Apply")
        layout.addWidget(self.btn_accel, row, 2)

        row += 1
        layout.addWidget(QtWidgets.QLabel("Speed (deg/s)"), row, 0)
        self.spin_speed = QtWidgets.QDoubleSpinBox()
        self.spin_speed.setRange(-1000.0, 1000.0)
        self.spin_speed.setSingleStep(0.5)
        self.spin_speed.setValue(2.0)
        layout.addWidget(self.spin_speed, row, 1)
        self.btn_speed = QtWidgets.QPushButton("Apply")
        layout.addWidget(self.btn_speed, row, 2)

        row += 1
        layout.addWidget(QtWidgets.QLabel("Position (deg)"), row, 0)
        self.spin_pos = QtWidgets.QDoubleSpinBox()
        self.spin_pos.setRange(-3600.0, 3600.0)
        self.spin_pos.setSingleStep(1.0)
        self.spin_pos.setValue(0.0)
        layout.addWidget(self.spin_pos, row, 1)
        self.btn_pos = QtWidgets.QPushButton("Apply")
        layout.addWidget(self.btn_pos, row, 2)

        row += 1
        self.btn_get_pos = QtWidgets.QPushButton("Read pos")
        self.btn_get_speed = QtWidgets.QPushButton("Read speed")
        self.btn_update = QtWidgets.QPushButton("Update")
        layout.addWidget(self.btn_get_pos, row, 0)
        layout.addWidget(self.btn_get_speed, row, 1)
        layout.addWidget(self.btn_update, row, 2)

        row += 1
        layout.addWidget(QtWidgets.QLabel("Mode"), row, 0)
        self.cmb_mode = QtWidgets.QComboBox()
        self.cmb_mode.addItems(["speed", "position"])
        layout.addWidget(self.cmb_mode, row, 1)
        self.btn_mode = QtWidgets.QPushButton("Set mode")
        layout.addWidget(self.btn_mode, row, 2)

        row += 1
        layout.addWidget(QtWidgets.QLabel("Movement"), row, 0)
        self.cmb_move = QtWidgets.QComboBox()
        self.cmb_move.addItems(["absolute", "relative"])
        layout.addWidget(self.cmb_move, row, 1)
        self.btn_move = QtWidgets.QPushButton("Set type")
        layout.addWidget(self.btn_move, row, 2)

        row += 1
        self.lbl_pos = QtWidgets.QLabel("pos: -")
        self.lbl_speed = QtWidgets.QLabel("speed: -")
        layout.addWidget(self.lbl_pos, row, 0, 1, 2)
        layout.addWidget(self.lbl_speed, row, 2)

        # ---- wire up ----
        self.btn_enable.clicked.connect(lambda: self._submit("enable", lambda a: a.axis_on()))
        self.btn_disable.clicked.connect(lambda: self._submit("disable", lambda a: a.axis_off()))
        self.btn_reset.clicked.connect(lambda: self._submit("reset", lambda a: a.axis_reset()))
        self.btn_accel.clicked.connect(
            lambda: self._submit("set_accel", lambda a, v=self.spin_accel.value(): a.set_acceleration(v)))
        self.btn_speed.clicked.connect(
            lambda: self._submit("set_speed", lambda a, v=self.spin_speed.value(): a.set_speed(v)))
        self.btn_pos.clicked.connect(
            lambda: self._submit("set_pos", lambda a, v=self.spin_pos.value(): a.set_position(v)))
        self.btn_update.clicked.connect(lambda: self._submit("update", lambda a: a.update()))
        self.btn_mode.clicked.connect(
            lambda: self._submit(
                "set_mode",
                lambda a, m=self.cmb_mode.currentText(): a.set_movement_mode(m)))
        self.btn_move.clicked.connect(
            lambda: self._submit(
                "set_movement_type",
                lambda a, m=self.cmb_move.currentText(): a.set_movement_type(m)))
        self.btn_get_pos.clicked.connect(lambda: self._submit(
            f"axis{self.axis_number}_get_pos", lambda a: a.get_position()))
        self.btn_get_speed.clicked.connect(lambda: self._submit(
            f"axis{self.axis_number}_get_speed", lambda a: a.get_speed()))

    def _submit(self, name: str, fn) -> None:
        if not self.motor.is_connected():
            self.motor.error.emit("Motor: not connected")
            return
        axis_num = self.axis_number
        worker = self.motor

        def _wrapped(_axis_num=axis_num, _fn=fn, _worker=worker):
            ax = _worker.axis(_axis_num)
            if ax is None:
                raise RuntimeError("axis unavailable")
            return _fn(ax)

        self.motor.submit(_wrapped, f"axis{self.axis_number}_{name}")

    @QtCore.pyqtSlot(str, object)
    def on_result(self, name: str, value) -> None:
        if name == f"axis{self.axis_number}_get_pos" and value is not None:
            try:
                self.lbl_pos.setText(f"pos: {float(value):.3f}")
            except (TypeError, ValueError):
                pass
        elif name == f"axis{self.axis_number}_get_speed" and value is not None:
            try:
                self.lbl_speed.setText(f"speed: {float(value):.3f}")
            except (TypeError, ValueError):
                pass


class MotorControlDock(QtWidgets.QDockWidget):
    """Dockable motor control panel with three tabs."""

    def __init__(self, motor: MotorWorker, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__("Motor / Gimbal Control", parent)
        self.motor = motor
        self.setAllowedAreas(QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea)
        self.setFeatures(
            QtWidgets.QDockWidget.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetFloatable
        )

        tabs = QtWidgets.QTabWidget()
        tabs.addTab(self._build_connection_tab(), "Connection")
        tabs.addTab(self._build_axes_tab(), "Axes")
        tabs.addTab(self._build_scanner_tab(), "Scanner")
        tabs.addTab(self._build_info_tab(), "Settings")

        wrapper = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(wrapper)
        v.setContentsMargins(4, 4, 4, 4)
        v.addWidget(tabs)
        self.setWidget(wrapper)

        # Wire signals from the worker to the UI
        self.motor.connection_changed.connect(self._on_connection_changed)
        self.motor.result.connect(self.axis1_widget.on_result)
        self.motor.result.connect(self.axis2_widget.on_result)
        self.motor.error.connect(self._append_log)
        self.motor.log.connect(self._append_log)

    # --- Connection tab ----------------------------------------------------

    def _build_connection_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        layout = QtWidgets.QGridLayout(w)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        layout.addWidget(QtWidgets.QLabel("IP address"), 0, 0)
        self.txt_ip = QtWidgets.QLineEdit(DEFAULT_MOTOR_HOST)
        layout.addWidget(self.txt_ip, 0, 1)

        layout.addWidget(QtWidgets.QLabel("Port"), 1, 0)
        self.spin_port = QtWidgets.QSpinBox()
        self.spin_port.setRange(1, 65535)
        self.spin_port.setValue(DEFAULT_MOTOR_PORT)
        layout.addWidget(self.spin_port, 1, 1)

        self.btn_connect = QtWidgets.QPushButton("Connect")
        self.btn_disconnect = QtWidgets.QPushButton("Disconnect")
        self.btn_disconnect.setEnabled(False)
        layout.addWidget(self.btn_connect, 2, 0)
        layout.addWidget(self.btn_disconnect, 2, 1)

        self.lbl_status = QtWidgets.QLabel("Status: disconnected")
        self.lbl_status.setStyleSheet("color: #c75050;")
        layout.addWidget(self.lbl_status, 3, 0, 1, 2)

        layout.addWidget(QtWidgets.QLabel("Activity log"), 4, 0, 1, 2)
        self.txt_log = QtWidgets.QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumBlockCount(500)
        layout.addWidget(self.txt_log, 5, 0, 1, 2)
        layout.setRowStretch(5, 1)

        self.btn_connect.clicked.connect(self._on_connect_clicked)
        self.btn_disconnect.clicked.connect(self._on_disconnect_clicked)

        return w

    def _on_connect_clicked(self) -> None:
        host = self.txt_ip.text().strip() or DEFAULT_MOTOR_HOST
        port = int(self.spin_port.value())
        self.motor.request_connect(host, port)
        self.lbl_status.setText(f"Status: connecting to {host}:{port} …")
        self.lbl_status.setStyleSheet("color: #c0a050;")

    def _on_disconnect_clicked(self) -> None:
        self.motor.request_disconnect()

    @QtCore.pyqtSlot(bool, str)
    def _on_connection_changed(self, connected: bool, message: str) -> None:
        if connected:
            self.lbl_status.setText(f"Status: {message}")
            self.lbl_status.setStyleSheet("color: #50c050;")
            self.btn_connect.setEnabled(False)
            self.btn_disconnect.setEnabled(True)
        else:
            self.lbl_status.setText(f"Status: {message}")
            self.lbl_status.setStyleSheet("color: #c75050;")
            self.btn_connect.setEnabled(True)
            self.btn_disconnect.setEnabled(False)
        self._append_log(message)

    @QtCore.pyqtSlot(str)
    def _append_log(self, message: str) -> None:
        self.txt_log.appendPlainText(message)

    # --- Axes tab ---------------------------------------------------------

    def _build_axes_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(w)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(8)

        # Per-axis groups side by side
        row = QtWidgets.QHBoxLayout()
        self.axis1_widget = _AxisControls(1, self.motor)
        self.axis2_widget = _AxisControls(2, self.motor)
        row.addWidget(self.axis1_widget)
        row.addWidget(self.axis2_widget)
        outer.addLayout(row)

        # Two-axis simultaneous group
        ssl = QtWidgets.QGroupBox("Two-axis simultaneous")
        gl = QtWidgets.QGridLayout(ssl)
        gl.setContentsMargins(8, 8, 8, 8)
        gl.setSpacing(6)

        gl.addWidget(QtWidgets.QLabel("SSL position - axis 1"), 0, 0)
        self.spin_ssl_p1 = QtWidgets.QDoubleSpinBox()
        self.spin_ssl_p1.setRange(-3600.0, 3600.0)
        self.spin_ssl_p1.setValue(0.0)
        gl.addWidget(self.spin_ssl_p1, 0, 1)

        gl.addWidget(QtWidgets.QLabel("SSL position - axis 2"), 0, 2)
        self.spin_ssl_p2 = QtWidgets.QDoubleSpinBox()
        self.spin_ssl_p2.setRange(-3600.0, 3600.0)
        self.spin_ssl_p2.setValue(0.0)
        gl.addWidget(self.spin_ssl_p2, 0, 3)

        gl.addWidget(QtWidgets.QLabel("Mode"), 0, 4)
        self.cmb_ssl_mode = QtWidgets.QComboBox()
        self.cmb_ssl_mode.addItems([
            "0 - last defined",
            "1 - abs/abs",
            "2 - rel/rel",
            "3 - abs/rel",
            "4 - rel/abs",
        ])
        gl.addWidget(self.cmb_ssl_mode, 0, 5)

        self.btn_ssl_pos = QtWidgets.QPushButton("Apply SSL position")
        gl.addWidget(self.btn_ssl_pos, 0, 6)

        gl.addWidget(QtWidgets.QLabel("SSL speed - axis 1"), 1, 0)
        self.spin_ssl_s1 = QtWidgets.QDoubleSpinBox()
        self.spin_ssl_s1.setRange(-1000.0, 1000.0)
        self.spin_ssl_s1.setValue(0.0)
        gl.addWidget(self.spin_ssl_s1, 1, 1)

        gl.addWidget(QtWidgets.QLabel("SSL speed - axis 2"), 1, 2)
        self.spin_ssl_s2 = QtWidgets.QDoubleSpinBox()
        self.spin_ssl_s2.setRange(-1000.0, 1000.0)
        self.spin_ssl_s2.setValue(0.0)
        gl.addWidget(self.spin_ssl_s2, 1, 3)

        self.btn_ssl_speed = QtWidgets.QPushButton("Apply SSL speed")
        gl.addWidget(self.btn_ssl_speed, 1, 6)

        outer.addWidget(ssl)

        # Jog pad
        jog = QtWidgets.QGroupBox("Jog (live gimbal)")
        jl = QtWidgets.QGridLayout(jog)
        jl.setContentsMargins(8, 8, 8, 8)
        jl.setSpacing(4)

        self.btn_jog_up = QtWidgets.QPushButton("\u25B2")
        self.btn_jog_down = QtWidgets.QPushButton("\u25BC")
        self.btn_jog_left = QtWidgets.QPushButton("\u25C0")
        self.btn_jog_right = QtWidgets.QPushButton("\u25B6")
        self.btn_jog_stop = QtWidgets.QPushButton("Stop")
        for b in (self.btn_jog_up, self.btn_jog_down, self.btn_jog_left,
                  self.btn_jog_right, self.btn_jog_stop):
            b.setMinimumWidth(40)
            b.setMinimumHeight(34)

        jl.addWidget(self.btn_jog_up, 0, 1)
        jl.addWidget(self.btn_jog_left, 1, 0)
        jl.addWidget(self.btn_jog_stop, 1, 1)
        jl.addWidget(self.btn_jog_right, 1, 2)
        jl.addWidget(self.btn_jog_down, 2, 1)

        jl.addWidget(QtWidgets.QLabel("Jog speed (deg/s)"), 0, 3)
        self.spin_jog_speed = QtWidgets.QDoubleSpinBox()
        self.spin_jog_speed.setRange(0.1, 200.0)
        self.spin_jog_speed.setSingleStep(0.5)
        self.spin_jog_speed.setValue(JOG_SPEED)
        jl.addWidget(self.spin_jog_speed, 1, 3)
        jl.setColumnStretch(4, 1)

        outer.addWidget(jog)
        outer.addStretch(1)

        # ---- wire SSL ----
        self.btn_ssl_pos.clicked.connect(self._on_ssl_position)
        self.btn_ssl_speed.clicked.connect(self._on_ssl_speed)

        # ---- wire jog ----
        self.btn_jog_up.clicked.connect(lambda: self._jog(0.0, +1.0))
        self.btn_jog_down.clicked.connect(lambda: self._jog(0.0, -1.0))
        self.btn_jog_left.clicked.connect(lambda: self._jog(-1.0, 0.0))
        self.btn_jog_right.clicked.connect(lambda: self._jog(+1.0, 0.0))
        self.btn_jog_stop.clicked.connect(lambda: self._jog(0.0, 0.0))

        return w

    def _on_ssl_position(self) -> None:
        if not self.motor.is_connected():
            self._append_log("Motor: not connected")
            return
        p1 = float(self.spin_ssl_p1.value())
        p2 = float(self.spin_ssl_p2.value())
        mode = int(self.cmb_ssl_mode.currentText().split(" ", 1)[0])
        worker = self.motor

        def _cmd(_p1=p1, _p2=p2, _m=mode, _w=worker):
            ax = _w.axis(1)
            if ax is None:
                raise RuntimeError("axis unavailable")
            return ax.SSL_position(_p1, _p2, _m)

        self.motor.submit(_cmd, "ssl_position")

    def _on_ssl_speed(self) -> None:
        if not self.motor.is_connected():
            self._append_log("Motor: not connected")
            return
        s1 = float(self.spin_ssl_s1.value())
        s2 = float(self.spin_ssl_s2.value())
        worker = self.motor

        def _cmd(_s1=s1, _s2=s2, _w=worker):
            ax = _w.axis(1)
            if ax is None:
                raise RuntimeError("axis unavailable")
            return ax.SSL_speed(_s1, _s2)

        self.motor.submit(_cmd, "ssl_speed")

    def _jog(self, sign_x: float, sign_y: float) -> None:
        """Live jog using simultaneous SSL_speed (axis1=yaw, axis2=pitch)."""
        if not self.motor.is_connected():
            self._append_log("Motor: not connected")
            return
        v = float(self.spin_jog_speed.value())
        s1 = sign_x * v
        s2 = sign_y * v
        worker = self.motor

        def _cmd(_s1=s1, _s2=s2, _w=worker):
            ax = _w.axis(1)
            if ax is None:
                raise RuntimeError("axis unavailable")
            return ax.SSL_speed(_s1, _s2)

        self.motor.submit(_cmd, "jog")

    # --- Scanner tab ------------------------------------------------------

    SCAN_FIELDS = [
        ("yaw_min",     "scn_yaw_min",     "Yaw min angle",   "Lowest yaw (axis 1) angle reached during the scan.",                "deg",   "SCN_set_yaw_min_angle  (cmd 0x0400)"),
        ("yaw_max",     "scn_yaw_max",     "Yaw max angle",   "Highest yaw (axis 1) angle reached during the scan.",               "deg",   "SCN_set_yaw_max_angle  (cmd 0x0401)"),
        ("pitch_min",   "scn_pitch_min",   "Pitch start",     "Pitch (axis 2) angle for the first row of the snake pattern.",      "deg",   "SCN_set_pitch_min_angle (cmd 0x0402)"),
        ("num_steps",   "scn_num_steps",   "Number of steps", "How many pitch rows are stacked in the snake pattern.",             "rows",  "SCN_set_num_steps  (cmd 0x0403)"),
        ("step_height", "scn_step_height", "Step height",     "Pitch increment between two consecutive rows of the snake.",        "deg",   "SCN_set_steps_height  (cmd 0x0404)"),
        ("scan_speed",  "scn_scan_speed",  "Scan speed",      "Angular speed used to traverse each yaw row.",                      "deg/s", "SCN_set_scan_speed  (cmd 0x0405)"),
        ("short_path",  "scn_short_path",  "Short path",      "When ON, the gimbal returns to start by the shortest path.",        "",      "SCN_Set_short_path  (cmd 0x0406)"),
    ]

    def _build_scanner_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(w)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        # Header
        header = QtWidgets.QLabel(
            "<b style='color:%s; letter-spacing:1px;'>SNAKE-SCAN PROGRAMMER</b><br>"
            "<span style='color:%s;'>Configure the area, then "
            "<i>Apply scanner settings</i>, then <i>Start snake scan</i>. Each "
            "command is sent over TCP and lit green once acknowledged.</span>"
            % (CLR_ACCENT_GLOW, CLR_TEXT_DIM)
        )
        header.setWordWrap(True)
        outer.addWidget(header)

        # Visual preview
        self.scan_preview = ScannerPreviewWidget()
        outer.addWidget(self.scan_preview)

        # Parameters group with LED + label + spin + unit + description
        params = QtWidgets.QGroupBox("Scan area & motion parameters")
        grid = QtWidgets.QGridLayout(params)
        grid.setContentsMargins(8, 14, 8, 8)
        grid.setSpacing(6)

        # Header row
        for i, header_text in enumerate(["", "Parameter", "Value", "Unit", "Command"]):
            lbl = QtWidgets.QLabel(header_text)
            lbl.setStyleSheet(f"color: {CLR_TEXT_DIM}; font-weight:700; "
                              f"text-transform: uppercase; letter-spacing: 1px;")
            grid.addWidget(lbl, 0, i)

        self._scan_leds: dict = {}
        self._scan_widgets: dict = {}

        defaults = {
            "yaw_min":     (-90.0, -3600.0, 3600.0, 1.0, False),
            "yaw_max":     (+90.0, -3600.0, 3600.0, 1.0, False),
            "pitch_min":   (-45.0, -3600.0, 3600.0, 1.0, False),
            "num_steps":   (5,     1,      255,    1,   True),
            "step_height": (5.0,   0.0,    360.0,  0.5, False),
            "scan_speed":  (5.0,   0.0,    1000.0, 0.5, False),
            "short_path":  (False, 0,      1,      0,   "bool"),
        }

        for r, (key, cmd_name, label, tooltip, unit, cmd_doc) in enumerate(self.SCAN_FIELDS, start=1):
            led = StatusLED()
            grid.addWidget(led, r, 0)
            self._scan_leds[cmd_name] = led

            lbl = QtWidgets.QLabel(label)
            lbl.setToolTip(tooltip)
            grid.addWidget(lbl, r, 1)

            cfg = defaults[key]
            if cfg[4] == "bool":
                widget: QtWidgets.QWidget = QtWidgets.QCheckBox()
                widget.setChecked(bool(cfg[0]))
            elif cfg[4] is True:
                widget = QtWidgets.QSpinBox()
                widget.setRange(int(cfg[1]), int(cfg[2]))
                widget.setSingleStep(int(cfg[3]))
                widget.setValue(int(cfg[0]))
            else:
                widget = QtWidgets.QDoubleSpinBox()
                widget.setRange(cfg[1], cfg[2])
                widget.setSingleStep(cfg[3])
                widget.setValue(cfg[0])
            widget.setToolTip(tooltip + f"\n\nCommand: {cmd_doc}")
            grid.addWidget(widget, r, 2)
            self._scan_widgets[key] = widget

            # Update preview live as the user edits values
            if isinstance(widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                widget.valueChanged.connect(self._refresh_preview)
            elif isinstance(widget, QtWidgets.QCheckBox):
                widget.toggled.connect(self._refresh_preview)

            unit_lbl = QtWidgets.QLabel(unit if unit else "\u2014")
            unit_lbl.setStyleSheet(f"color: {CLR_TEXT_DIM};")
            grid.addWidget(unit_lbl, r, 3)

            cmd_lbl = QtWidgets.QLabel(cmd_doc)
            cmd_lbl.setStyleSheet(
                f"color: {CLR_ACCENT_DIM}; font-family: 'Consolas','Courier New',monospace; font-size: 8pt;"
            )
            grid.addWidget(cmd_lbl, r, 4)

        # Convenience aliases used by other code
        self.spin_yaw_min     = self._scan_widgets["yaw_min"]
        self.spin_yaw_max     = self._scan_widgets["yaw_max"]
        self.spin_pitch_min   = self._scan_widgets["pitch_min"]
        self.spin_num_steps   = self._scan_widgets["num_steps"]
        self.spin_step_height = self._scan_widgets["step_height"]
        self.spin_scan_speed  = self._scan_widgets["scan_speed"]
        self.chk_short        = self._scan_widgets["short_path"]

        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(4, 2)
        outer.addWidget(params)

        # Action buttons
        actions = QtWidgets.QHBoxLayout()
        self.btn_apply_scan = QtWidgets.QPushButton("Apply scanner settings")
        self.btn_apply_scan.setToolTip("Send all SCN_set_* commands to the controller in order.")
        self.btn_start_scan = QtWidgets.QPushButton("\u25B6  Start snake scan")
        self.btn_start_scan.setToolTip("SCN_start_scan_mode_snake (0x040D) - begin snake-pattern scanning.")
        self.btn_stop_scan = QtWidgets.QPushButton("\u25A0  Stop scan")
        self.btn_stop_scan.setToolTip("SCN_stop_scan (0x0408) - stop scanning immediately.")

        # Distinct styling for primary actions
        self.btn_start_scan.setStyleSheet(
            f"QPushButton {{ background: {CLR_OK}; color: #06141a; border: 1px solid {CLR_OK}; }}"
            f"QPushButton:hover {{ background: #45ffae; }}"
        )
        self.btn_stop_scan.setStyleSheet(
            f"QPushButton {{ background: {CLR_ERR}; color: #160a0e; border: 1px solid {CLR_ERR}; }}"
            f"QPushButton:hover {{ background: #ff7587; }}"
        )

        actions.addWidget(self.btn_apply_scan)
        actions.addStretch(1)
        actions.addWidget(self.btn_start_scan)
        actions.addWidget(self.btn_stop_scan)
        outer.addLayout(actions)

        outer.addStretch(1)

        self.btn_apply_scan.clicked.connect(self._on_apply_scanner_settings)
        self.btn_start_scan.clicked.connect(self._on_start_scan)
        self.btn_stop_scan.clicked.connect(self._on_stop_scan)

        # Listen for command results to flip the LEDs to OK/ERROR
        self.motor.result.connect(self._on_scan_result)
        self.motor.error.connect(self._on_scan_error_msg)

        # Initial preview render
        self._refresh_preview()

        return w

    def _refresh_preview(self) -> None:
        if not hasattr(self, "scan_preview"):
            return
        self.scan_preview.set_params(
            yaw_min=float(self.spin_yaw_min.value()),
            yaw_max=float(self.spin_yaw_max.value()),
            pitch_min=float(self.spin_pitch_min.value()),
            num_steps=int(self.spin_num_steps.value()),
            step_height=float(self.spin_step_height.value()),
            scan_speed=float(self.spin_scan_speed.value()),
            short_path=bool(self.chk_short.isChecked()),
        )

    @QtCore.pyqtSlot(str, object)
    def _on_scan_result(self, name: str, value) -> None:
        if name in self._scan_leds:
            ok = bool(value) if isinstance(value, bool) else value is not None
            self._scan_leds[name].set_state("ok" if ok else "error")
        elif name == "scn_start":
            for led in self._scan_leds.values():
                pass  # leave unchanged

    @QtCore.pyqtSlot(str)
    def _on_scan_error_msg(self, msg: str) -> None:
        # Mark any LED whose command name appears in the message as error
        for cmd_name, led in self._scan_leds.items():
            if cmd_name in msg:
                led.set_state("error")

    def _scan_axis(self) -> Optional[MotorControl]:
        return self.motor.axis(1)

    def _on_apply_scanner_settings(self) -> None:
        if not self.motor.is_connected():
            self._append_log("Motor: not connected")
            return
        yaw_min = float(self.spin_yaw_min.value())
        yaw_max = float(self.spin_yaw_max.value())
        pitch_min = float(self.spin_pitch_min.value())
        num_steps = int(self.spin_num_steps.value())
        step_h = float(self.spin_step_height.value())
        scan_v = float(self.spin_scan_speed.value())
        short_p = bool(self.chk_short.isChecked())
        worker = self.motor

        # Flip every LED to "pending" until results come back
        for led in self._scan_leds.values():
            led.set_state("pending")

        def _enqueue(name, fn):
            worker.submit(fn, name)

        _enqueue("scn_yaw_min",     lambda: worker.axis(1).SCN_set_yaw_min_angle(yaw_min))
        _enqueue("scn_yaw_max",     lambda: worker.axis(1).SCN_set_yaw_max_angle(yaw_max))
        _enqueue("scn_pitch_min",   lambda: worker.axis(1).SCN_set_pitch_min_angle(pitch_min))
        _enqueue("scn_num_steps",   lambda: worker.axis(1).SCN_set_num_steps(num_steps))
        _enqueue("scn_step_height", lambda: worker.axis(1).SCN_set_steps_height(step_h))
        _enqueue("scn_scan_speed",  lambda: worker.axis(1).SCN_set_scan_speed(scan_v))
        _enqueue("scn_short_path",  lambda: worker.axis(1).SCN_Set_short_path(short_p))

    def _on_start_scan(self) -> None:
        if not self.motor.is_connected():
            self._append_log("Motor: not connected")
            return
        worker = self.motor
        worker.submit(lambda: worker.axis(1).SCN_start_scan_mode_snake(), "scn_start")

    def _on_stop_scan(self) -> None:
        if not self.motor.is_connected():
            self._append_log("Motor: not connected")
            return
        worker = self.motor
        worker.submit(lambda: worker.axis(1).SCN_stop_scan(), "scn_stop")

    # --- Settings / Info tab ----------------------------------------------

    def _build_info_tab(self) -> QtWidgets.QWidget:
        """Read-only display of camera + frequency-detection settings."""
        outer = QtWidgets.QWidget()
        outer_layout = QtWidgets.QVBoxLayout(outer)
        outer_layout.setContentsMargins(6, 6, 6, 6)
        outer_layout.setSpacing(8)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        outer_layout.addWidget(scroll)

        body = QtWidgets.QWidget()
        body_layout = QtWidgets.QVBoxLayout(body)
        body_layout.setContentsMargins(6, 6, 6, 6)
        body_layout.setSpacing(10)
        scroll.setWidget(body)

        # Section: Frequency detection
        body_layout.addWidget(self._make_section(
            "Frequency Detection",
            [
                ("Min frequency",       f"{MIN_FREQ} Hz",
                 "FrequencyMapAsyncAlgorithm: lowest detectable frequency"),
                ("Max frequency",       f"{MAX_FREQ} Hz",
                 "FrequencyMapAsyncAlgorithm: highest detectable frequency"),
                ("Filter length",       f"{FILTER_LENGTH}",
                 "Number of successive periods needed to confirm a vibration"),
                ("Max period diff",     f"{MAX_PERIOD_DIFF} \u00B5s",
                 "Stability threshold between two consecutive periods"),
                ("Update frequency",    f"{UPDATE_FREQ_HZ} Hz",
                 "Rate at which the frequency map callback fires"),
                ("Frequency precision", f"{FREQ_PRECISION_HZ} Hz",
                 "Width of histogram bins for the heat-map"),
                ("Min pixel count",     f"{MIN_PIXEL_COUNT}",
                 "Smallest cluster (in pixels) considered a real object"),
                ("Delta-T (events)",    f"{DELTA_T:.0f} \u00B5s",
                 "Window size of each event batch consumed by EventsIterator"),
            ],
        ))

        # Section: Clustering
        body_layout.addWidget(self._make_section(
            "Object Clustering (DBSCAN)",
            [
                ("Threshold",   f"{CLUSTER_THRESHOLD}",
                 "Minimum frequency value for a pixel to participate"),
                ("EPS",         f"{CLUSTER_EPS}",
                 "Maximum distance between points to belong to the same cluster"),
                ("Min samples", f"{CLUSTER_MIN_SAMPLES}",
                 "Minimum number of points required to form a cluster"),
                ("Max tracked objects", f"{MAX_TRACKED_OBJECTS}",
                 "Largest number of objects shown in plots / overlays"),
            ],
        ))

        # Section: Camera biases
        bias_rows = [
            ("APPLY_CUSTOM_BIASES", str(_get_attr(_cb, "APPLY_CUSTOM_BIASES", "?"))),
            ("BIAS_DIFF",     str(_get_attr(_cb, "BIAS_DIFF", "?"))),
            ("BIAS_DIFF_OFF", str(_get_attr(_cb, "BIAS_DIFF_OFF", "?"))),
            ("BIAS_DIFF_ON",  str(_get_attr(_cb, "BIAS_DIFF_ON", "?"))),
            ("BIAS_FO",       str(_get_attr(_cb, "BIAS_FO", "?"))),
            ("BIAS_HPF",      str(_get_attr(_cb, "BIAS_HPF", "?"))),
            ("BIAS_REFR",     str(_get_attr(_cb, "BIAS_REFR", "?"))),
        ]
        body_layout.addWidget(self._make_section("Camera Biases", bias_rows))

        # Section: ROI
        roi_w = _get_attr(_cb, "ROI_WINDOW", None)
        if isinstance(roi_w, tuple) and len(roi_w) == 4:
            roi_str = f"x={roi_w[0]}, y={roi_w[1]}, w={roi_w[2]}, h={roi_w[3]}"
        else:
            roi_str = str(roi_w)
        body_layout.addWidget(self._make_section(
            "Region of Interest (ROI)",
            [
                ("APPLY_ROI",   str(_get_attr(_cb, "APPLY_ROI", "?"))),
                ("ROI_ENABLED", str(_get_attr(_cb, "ROI_ENABLED", "?"))),
                ("ROI_MODE",    str(_get_attr(_cb, "ROI_MODE", "?"))),
                ("ROI_WINDOW",  roi_str),
            ],
        ))

        # Section: Anti-flicker
        body_layout.addWidget(self._make_section(
            "Anti-flicker",
            [
                ("APPLY_ANTIFLICKER",         str(_get_attr(_cb, "APPLY_ANTIFLICKER", "?"))),
                ("ANTIFLICKER_ENABLED",       str(_get_attr(_cb, "ANTIFLICKER_ENABLED", "?"))),
                ("ANTIFLICKER_MODE",          str(_get_attr(_cb, "ANTIFLICKER_MODE", "?"))),
                ("ANTIFLICKER_MIN_FREQ",      f"{_get_attr(_cb, 'ANTIFLICKER_MIN_FREQ', '?')} Hz"),
                ("ANTIFLICKER_MAX_FREQ",      f"{_get_attr(_cb, 'ANTIFLICKER_MAX_FREQ', '?')} Hz"),
                ("ANTIFLICKER_DUTY_CYCLE",    f"{_get_attr(_cb, 'ANTIFLICKER_DUTY_CYCLE', '?')} %"),
                ("ANTIFLICKER_START_THRESH",  str(_get_attr(_cb, "ANTIFLICKER_START_THRESHOLD", "?"))),
                ("ANTIFLICKER_STOP_THRESH",   str(_get_attr(_cb, "ANTIFLICKER_STOP_THRESHOLD", "?"))),
            ],
        ))

        # Section: ERC
        body_layout.addWidget(self._make_section(
            "Event Rate Controller (ERC)",
            [
                ("APPLY_ERC",         str(_get_attr(_cb, "APPLY_ERC", "?"))),
                ("ERC_ENABLED",       str(_get_attr(_cb, "ERC_ENABLED", "?"))),
                ("ERC_CD_EVENT_RATE", str(_get_attr(_cb, "ERC_CD_EVENT_RATE", "?"))),
                ("ERC_CD_EVENT_COUNT",str(_get_attr(_cb, "ERC_CD_EVENT_COUNT", "?"))),
            ],
        ))

        # Section: Event Trail Filter
        body_layout.addWidget(self._make_section(
            "Event Trail Filter",
            [
                ("APPLY_EVENT_TRAIL_FILTER",       str(_get_attr(_cb, "APPLY_EVENT_TRAIL_FILTER", "?"))),
                ("EVENT_TRAIL_FILTER_ENABLED",     str(_get_attr(_cb, "EVENT_TRAIL_FILTER_ENABLED", "?"))),
                ("EVENT_TRAIL_FILTER_TYPE",        str(_get_attr(_cb, "EVENT_TRAIL_FILTER_TYPE", "?"))),
                ("EVENT_TRAIL_FILTER_THRESHOLD_US",
                 f"{_get_attr(_cb, 'EVENT_TRAIL_FILTER_THRESHOLD_US', '?')} \u00B5s"),
            ],
        ))

        # Section: Camera info
        body_layout.addWidget(self._make_section(
            "Camera",
            [
                ("CAMERA_SERIAL",  str(_get_attr(_cb, "CAMERA_SERIAL", "")) or "(first available)"),
                ("Apply biases on live camera", str(APPLY_BIASES_ON_LIVE_CAMERA)),
                ("Replay factor",  f"{REPLAY_FACTOR}"),
                ("Window names",   f"{WINDOW_NAME!r}, {WINDOW_NAME_1!r}"),
            ],
        ))

        body_layout.addStretch(1)
        return outer

    @staticmethod
    def _make_section(title: str, rows: List[Tuple[str, str]] | List[Tuple[str, str, str]]) -> QtWidgets.QGroupBox:
        gb = QtWidgets.QGroupBox(title)
        gl = QtWidgets.QGridLayout(gb)
        gl.setContentsMargins(10, 16, 10, 10)
        gl.setSpacing(6)

        for r, row in enumerate(rows):
            tooltip = ""
            if len(row) == 3:
                key, value, tooltip = row
            else:
                key, value = row[0], row[1]

            kl = QtWidgets.QLabel(key)
            kl.setStyleSheet(f"color: {CLR_TEXT_DIM};")
            if tooltip:
                kl.setToolTip(tooltip)

            vl = QtWidgets.QLabel(str(value))
            vl.setStyleSheet(
                f"color: {CLR_ACCENT_GLOW}; font-family: 'Consolas','Courier New',monospace;"
                f"font-weight: 700;"
            )
            vl.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            if tooltip:
                vl.setToolTip(tooltip)

            gl.addWidget(kl, r, 0)
            gl.addWidget(vl, r, 1)

        gl.setColumnStretch(0, 1)
        gl.setColumnStretch(1, 2)
        return gb


def _get_attr(module, name: str, default):
    """Safely fetch an attribute from a module or return a default."""
    try:
        return getattr(module, name, default)
    except Exception:  # noqa: BLE001
        return default


# =============================================================================
# Branding banner
# =============================================================================

class LogoBanner(QtWidgets.QFrame):
    """Top banner: CAPTURE logo on the left, app title and subtitle on the right."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setObjectName("LogoBanner")
        self.setFixedHeight(72)
        self.setStyleSheet(f"""
            QFrame#LogoBanner {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {CLR_BG_2}, stop:0.5 {CLR_PANEL}, stop:1 {CLR_BG_2});
                border-bottom: 2px solid {CLR_ACCENT};
            }}
            QLabel#bannerTitle {{
                color: {CLR_ACCENT_GLOW};
                font-size: 18pt;
                font-weight: 800;
                letter-spacing: 4px;
                background: transparent;
            }}
            QLabel#bannerSub {{
                color: {CLR_TEXT_DIM};
                font-size: 10pt;
                font-style: italic;
                letter-spacing: 1px;
                background: transparent;
            }}
            QLabel#bannerLogo {{ background: transparent; }}
        """)

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(16, 6, 18, 6)
        h.setSpacing(18)

        # Logo (loaded from disk; falls back to text if missing)
        logo_lbl = QtWidgets.QLabel(objectName="bannerLogo")
        if os.path.isfile(LOGO_PATH):
            pix = QtGui.QPixmap(LOGO_PATH)
            if not pix.isNull():
                scaled = pix.scaledToHeight(56, QtCore.Qt.SmoothTransformation)
                logo_lbl.setPixmap(scaled)
        if logo_lbl.pixmap() is None or logo_lbl.pixmap().isNull():
            logo_lbl.setText("CAPTURE+")
            logo_lbl.setObjectName("bannerTitle")
        h.addWidget(logo_lbl)

        # Vertical separator
        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.VLine)
        sep.setStyleSheet(f"color: {CLR_ACCENT_DIM};")
        h.addWidget(sep)

        # Title block
        text_box = QtWidgets.QVBoxLayout()
        text_box.setContentsMargins(0, 0, 0, 0)
        text_box.setSpacing(0)
        title = QtWidgets.QLabel("VIBRATION ESTIMATION SUITE", objectName="bannerTitle")
        sub = QtWidgets.QLabel("Event-camera frequency detection \u2022 Gimbal control \u2022 Real-time analytics",
                                objectName="bannerSub")
        text_box.addWidget(title)
        text_box.addWidget(sub)
        h.addLayout(text_box, 1)

        # Right-side telemetry pill (filled from the main window)
        self.telemetry_label = QtWidgets.QLabel("")
        self.telemetry_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.telemetry_label.setStyleSheet(
            f"color: {CLR_ACCENT}; font-weight: 700; letter-spacing: 1px;"
            f"background: transparent;"
        )
        h.addWidget(self.telemetry_label)

    def set_telemetry(self, text: str) -> None:
        self.telemetry_label.setText(text)


# =============================================================================
# Detection indicator (overlay-style badge over the vibration view)
# =============================================================================

class DetectionBadge(QtWidgets.QFrame):
    """Compact badge that lights up when objects are detected.

    Shows the number of detected objects and the dominant frequency of each.
    """

    OBJECT_COLORS = ["#ff6464", "#64ff96", "#64a0ff"]

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setObjectName("DetectionBadge")
        self.setFixedHeight(38)
        self._idle_style = (
            f"QFrame#DetectionBadge {{"
            f"  background: {CLR_BG_2};"
            f"  border: 1px solid {CLR_BORDER};"
            f"  border-radius: 6px;"
            f"}}"
        )
        self._active_style = (
            f"QFrame#DetectionBadge {{"
            f"  background: qlineargradient(x1:0, y1:0, x2:1, y2:0,"
            f"    stop:0 rgba(0, 212, 255, 0.18), stop:1 rgba(94, 236, 255, 0.06));"
            f"  border: 1px solid {CLR_ACCENT};"
            f"  border-radius: 6px;"
            f"}}"
        )
        self.setStyleSheet(self._idle_style)

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(10, 4, 10, 4)
        h.setSpacing(10)

        self.dot = QtWidgets.QLabel("\u25CF")
        self.dot.setStyleSheet(f"color: {CLR_TEXT_DIM}; font-size: 14pt; background: transparent;")
        h.addWidget(self.dot)

        self.title = QtWidgets.QLabel("NO OBJECTS")
        self.title.setStyleSheet(
            f"color: {CLR_TEXT_DIM}; font-weight: 700; letter-spacing: 1px; background: transparent;"
        )
        h.addWidget(self.title)

        self.freq_box = QtWidgets.QLabel("")
        self.freq_box.setStyleSheet(
            f"color: {CLR_TEXT}; font-family: 'Consolas','Courier New',monospace;"
            f"background: transparent;"
        )
        self.freq_box.setTextFormat(QtCore.Qt.RichText)
        h.addWidget(self.freq_box, 1)

    def update_detection(self, num_objects: int, dominant_freqs: List[float]) -> None:
        if num_objects <= 0:
            self.setStyleSheet(self._idle_style)
            self.dot.setStyleSheet(
                f"color: {CLR_TEXT_DIM}; font-size: 14pt; background: transparent;"
            )
            self.title.setText("NO OBJECTS")
            self.title.setStyleSheet(
                f"color: {CLR_TEXT_DIM}; font-weight: 700; letter-spacing: 1px; background: transparent;"
            )
            self.freq_box.setText("")
            return

        self.setStyleSheet(self._active_style)
        self.dot.setStyleSheet(
            f"color: {CLR_OK}; font-size: 14pt; background: transparent;"
        )
        self.title.setText(f"{num_objects} OBJECT{'S' if num_objects > 1 else ''} DETECTED")
        self.title.setStyleSheet(
            f"color: {CLR_ACCENT_GLOW}; font-weight: 800; letter-spacing: 1px; background: transparent;"
        )

        chips = []
        for i, f in enumerate(dominant_freqs[:3]):
            color = self.OBJECT_COLORS[i % len(self.OBJECT_COLORS)]
            try:
                txt = f"{float(f):.1f} Hz"
            except (TypeError, ValueError):
                txt = "-- Hz"
            chips.append(
                f"<span style='color:{color}; font-weight:700;'>"
                f"\u25A0 OBJ{i + 1}: {txt}</span>"
            )
        self.freq_box.setText("&nbsp;&nbsp;&nbsp;".join(chips))


# =============================================================================
# Small reusable pieces
# =============================================================================

class StatusLED(QtWidgets.QLabel):
    """Small colored circle indicating a status (idle / sent / ok / error)."""

    STATES = {
        "idle":  CLR_TEXT_DIM,
        "pending": CLR_WARN,
        "ok":    CLR_OK,
        "error": CLR_ERR,
    }

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setFixedSize(14, 14)
        self._state = "idle"
        self._render()

    def set_state(self, state: str) -> None:
        if state not in self.STATES:
            state = "idle"
        self._state = state
        self._render()

    def _render(self) -> None:
        color = self.STATES[self._state]
        self.setStyleSheet(
            f"background: {color}; border-radius: 7px; border: 1px solid rgba(0,0,0,0.4);"
        )


class ScannerPreviewWidget(QtWidgets.QFrame):
    """Visual snake-scan preview drawn from yaw/pitch parameters."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        self.setStyleSheet(
            f"background: {CLR_BG_2}; border: 1px solid {CLR_BORDER}; border-radius: 6px;"
        )
        self._yaw_min = -90.0
        self._yaw_max = +90.0
        self._pitch_min = -45.0
        self._num_steps = 5
        self._step_height = 5.0
        self._scan_speed = 5.0
        self._short = False

    def set_params(self, yaw_min: float, yaw_max: float, pitch_min: float,
                   num_steps: int, step_height: float, scan_speed: float,
                   short_path: bool) -> None:
        self._yaw_min = yaw_min
        self._yaw_max = yaw_max
        self._pitch_min = pitch_min
        self._num_steps = max(1, int(num_steps))
        self._step_height = max(0.0, step_height)
        self._scan_speed = scan_speed
        self._short = bool(short_path)
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        super().paintEvent(event)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)

        rect = self.rect().adjusted(46, 18, -16, -34)
        if rect.width() <= 30 or rect.height() <= 30:
            p.end()
            return

        # Frame for scan area
        p.setPen(QtGui.QPen(QtGui.QColor(CLR_BORDER), 1, QtCore.Qt.DashLine))
        p.setBrush(QtGui.QColor(CLR_PANEL))
        p.drawRoundedRect(rect, 4, 4)

        # Axis labels
        font_small = QtGui.QFont(self.font())
        font_small.setPointSize(8)
        p.setFont(font_small)
        p.setPen(QtGui.QColor(CLR_TEXT_DIM))
        p.drawText(rect.left() - 4, rect.top() - 4, "pitch \u25B2")
        p.drawText(rect.right() - 50, rect.bottom() + 18, "yaw \u25B6")
        p.drawText(rect.left() - 38, rect.top() + 10,
                   f"{self._pitch_min + self._num_steps * self._step_height:.0f}\u00B0")
        p.drawText(rect.left() - 38, rect.bottom(), f"{self._pitch_min:.0f}\u00B0")
        p.drawText(rect.left() - 18, rect.bottom() + 18, f"{self._yaw_min:.0f}\u00B0")
        p.drawText(rect.right() - 28, rect.bottom() + 18, f"{self._yaw_max:.0f}\u00B0")

        # Snake path
        n = self._num_steps
        if n <= 0:
            p.end()
            return
        rows = n
        x_left = rect.left() + 10
        x_right = rect.right() - 10
        if rows == 1:
            ys = [rect.bottom() - 10]
        else:
            spacing = (rect.height() - 20) / (rows - 1)
            ys = [rect.bottom() - 10 - i * spacing for i in range(rows)]

        pen = QtGui.QPen(QtGui.QColor(CLR_ACCENT), 2.0)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        p.setPen(pen)

        path = QtGui.QPainterPath()
        path.moveTo(x_left, ys[0])
        for i, y in enumerate(ys):
            if i % 2 == 0:
                path.lineTo(x_right, y)
                if i + 1 < len(ys):
                    path.lineTo(x_right, ys[i + 1])
            else:
                path.lineTo(x_left, y)
                if i + 1 < len(ys):
                    path.lineTo(x_left, ys[i + 1])
        p.drawPath(path)

        # Direction arrow at the start
        p.setBrush(QtGui.QColor(CLR_ACCENT))
        p.drawEllipse(QtCore.QPointF(x_left, ys[0]), 4.0, 4.0)
        p.setPen(QtGui.QColor(CLR_ACCENT_GLOW))
        p.drawText(QtCore.QPointF(x_left - 24, ys[0] + 4), "start")

        # Caption
        caption = (
            f"Snake scan: {n} rows \u00D7 step {self._step_height:.1f}\u00B0  |  "
            f"yaw {self._yaw_min:.0f}\u00B0\u2192{self._yaw_max:.0f}\u00B0  |  "
            f"speed {self._scan_speed:.1f}\u00B0/s"
            + ("  |  short-path ON" if self._short else "")
        )
        p.setPen(QtGui.QColor(CLR_TEXT_DIM))
        font_caption = QtGui.QFont(self.font())
        font_caption.setPointSize(8)
        p.setFont(font_caption)
        p.drawText(rect.left(), self.height() - 6, caption)
        p.end()


# =============================================================================
# Main window
# =============================================================================

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vibration estimation - Event Camera + Gimbal Control")
        self.resize(1500, 950)

        # --- Camera workers ---
        self.event_worker: Optional[EventWorker] = None
        self._current_file_path = EVENT_FILE_PATH
        self._apply_biases = APPLY_BIASES_ON_LIVE_CAMERA

        # --- Motor worker (always running) ---
        self.motor_worker = MotorWorker()
        self.motor_worker.start()

        # --- Build UI ---
        self._build_central()
        self._build_dock()
        self._build_toolbar()
        self._build_statusbar()

        # Wire status signals
        self.motor_worker.connection_changed.connect(self._on_motor_status)

    # -----------------------------------------------------------------------
    # UI construction
    # -----------------------------------------------------------------------

    def _build_central(self) -> None:
        # The whole central area is a column with the banner on top and a splitter below
        central = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(central)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)

        # Branding banner (CAPTURE logo + title)
        self.banner = LogoBanner()
        col.addWidget(self.banner)

        # Vertical splitter: top = images, bottom = plot panel
        v_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)

        # Horizontal splitter for the two image panels
        h_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)

        # Vibration estimation group with detection badge on top
        vib_group = QtWidgets.QGroupBox(WINDOW_NAME)
        vib_layout = QtWidgets.QVBoxLayout(vib_group)
        vib_layout.setContentsMargins(8, 8, 8, 8)
        vib_layout.setSpacing(6)
        self.detection_badge = DetectionBadge()
        vib_layout.addWidget(self.detection_badge)
        self.vib_view = ImageView("Waiting for vibration map \u2026")
        vib_layout.addWidget(self.vib_view, 1)

        # Event Frame group
        evf_group = QtWidgets.QGroupBox(WINDOW_NAME_1)
        evf_layout = QtWidgets.QVBoxLayout(evf_group)
        evf_layout.setContentsMargins(8, 8, 8, 8)
        self.evf_view = ImageView("Waiting for event frame \u2026")
        evf_layout.addWidget(self.evf_view)

        h_split.addWidget(vib_group)
        h_split.addWidget(evf_group)
        h_split.setStretchFactor(0, 1)
        h_split.setStretchFactor(1, 1)

        v_split.addWidget(h_split)

        if ENABLE_REALTIME_PLOT:
            self.plot_panel = PlotPanel(
                buffer_size=PLOT_BUFFER_SIZE,
                image_center=(0, 0),
                max_objects=MAX_TRACKED_OBJECTS,
                update_interval=PLOT_UPDATE_INTERVAL,
            )
            v_split.addWidget(self.plot_panel)
        else:
            self.plot_panel = None

        v_split.setStretchFactor(0, 3)
        v_split.setStretchFactor(1, 2)

        col.addWidget(v_split, 1)
        self.setCentralWidget(central)

    def _build_dock(self) -> None:
        self.motor_dock = MotorControlDock(self.motor_worker, self)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.motor_dock)

    def _build_toolbar(self) -> None:
        tb = self.addToolBar("Controls")
        tb.setMovable(False)

        self.act_start = tb.addAction("Start")
        self.act_stop = tb.addAction("Stop")
        self.act_restart = tb.addAction("Restart")
        tb.addSeparator()
        self.act_open_file = tb.addAction("Open file …")
        self.act_use_camera = tb.addAction("Use live camera")
        tb.addSeparator()
        self.act_biases = tb.addAction("Apply biases on live camera")
        self.act_biases.setCheckable(True)
        self.act_biases.setChecked(APPLY_BIASES_ON_LIVE_CAMERA)

        self.act_stop.setEnabled(False)
        self.act_restart.setEnabled(False)

        self.act_start.triggered.connect(self._on_start_clicked)
        self.act_stop.triggered.connect(self._on_stop_clicked)
        self.act_restart.triggered.connect(self._on_restart_clicked)
        self.act_open_file.triggered.connect(self._on_open_file)
        self.act_use_camera.triggered.connect(self._on_use_camera)
        self.act_biases.toggled.connect(self._on_biases_toggled)

    def _build_statusbar(self) -> None:
        sb = self.statusBar()
        self.lbl_camera_status = QtWidgets.QLabel("Camera: idle")
        self.lbl_motor_status = QtWidgets.QLabel("Motor: disconnected")
        self.lbl_source = QtWidgets.QLabel(self._source_label())
        sb.addWidget(self.lbl_camera_status)
        sb.addPermanentWidget(self.lbl_source)
        sb.addPermanentWidget(self.lbl_motor_status)

    def _source_label(self) -> str:
        if self._current_file_path:
            return f"Source: {self._current_file_path}"
        return "Source: live camera"

    # -----------------------------------------------------------------------
    # Toolbar actions
    # -----------------------------------------------------------------------

    def _on_open_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select event file", "",
            "Event files (*.raw *.hdf5 *.h5);;All files (*)")
        if path:
            self._current_file_path = path
            self.lbl_source.setText(self._source_label())

    def _on_use_camera(self) -> None:
        self._current_file_path = ""
        self.lbl_source.setText(self._source_label())

    def _on_biases_toggled(self, checked: bool) -> None:
        self._apply_biases = checked

    def _on_start_clicked(self) -> None:
        if self.event_worker is not None and self.event_worker.isRunning():
            return
        self._spawn_worker()

    def _on_stop_clicked(self) -> None:
        self._stop_worker(wait=False)

    def _on_restart_clicked(self) -> None:
        self._stop_worker(wait=True)
        self._spawn_worker()

    # -----------------------------------------------------------------------
    # Worker lifecycle
    # -----------------------------------------------------------------------

    def _spawn_worker(self) -> None:
        # Reset graph + image views every time a new run starts so each video
        # gets a fresh plot history.
        if self.plot_panel is not None:
            self.plot_panel.reset_buffers()
        self.vib_view.clear_view()
        self.evf_view.clear_view()
        self.detection_badge.update_detection(0, [])

        worker = EventWorker(
            file_path=self._current_file_path,
            apply_biases=self._apply_biases,
            enable_latency=ENABLE_LATENCY,
        )
        worker.vibration_ready.connect(self._on_vibration_ready, QtCore.Qt.QueuedConnection)
        worker.event_frame_ready.connect(self.evf_view.update_frame, QtCore.Qt.QueuedConnection)
        worker.sensor_size_ready.connect(self._on_sensor_size, QtCore.Qt.QueuedConnection)
        worker.status.connect(self._on_camera_status, QtCore.Qt.QueuedConnection)
        worker.error.connect(self._on_camera_error, QtCore.Qt.QueuedConnection)
        worker.finished_ok.connect(self._on_camera_finished, QtCore.Qt.QueuedConnection)
        worker.finished.connect(worker.deleteLater)

        self.event_worker = worker
        worker.start()

        self.act_start.setEnabled(False)
        self.act_stop.setEnabled(True)
        self.act_restart.setEnabled(True)
        self.lbl_camera_status.setText("Camera: starting \u2026")
        self.banner.set_telemetry("CAPTURING\u2026")

    def _stop_worker(self, wait: bool = True) -> None:
        worker = self.event_worker
        if worker is None:
            return
        worker.request_stop()
        if wait:
            if not worker.wait(8000):
                worker.terminate()
                worker.wait(2000)
        self.event_worker = None
        self.act_start.setEnabled(True)
        self.act_stop.setEnabled(False)
        self.act_restart.setEnabled(False)
        self.lbl_camera_status.setText("Camera: stopped")
        self.banner.set_telemetry("STOPPED")

    # -----------------------------------------------------------------------
    # Worker -> UI signal handlers
    # -----------------------------------------------------------------------

    @QtCore.pyqtSlot(np.ndarray, int, list, list, list)
    def _on_vibration_ready(self, img: np.ndarray, ts: int, boxes: list,
                            num_pixels: list, dominant_freqs: list) -> None:
        self.vib_view.update_frame(img)
        self.detection_badge.update_detection(len(boxes), dominant_freqs)
        if self.plot_panel is not None:
            self.plot_panel.update_data(ts, boxes, num_pixels, dominant_freqs)

    @QtCore.pyqtSlot(int, int)
    def _on_sensor_size(self, width: int, height: int) -> None:
        if self.plot_panel is not None:
            self.plot_panel.set_image_center(width // 2, height // 2)
        self.lbl_camera_status.setText(f"Camera: running ({width}x{height})")
        self.banner.set_telemetry(f"\u25CF LIVE  {width}x{height}")

    @QtCore.pyqtSlot(str)
    def _on_camera_status(self, message: str) -> None:
        self.lbl_camera_status.setText(f"Camera: {message}")

    @QtCore.pyqtSlot(str)
    def _on_camera_error(self, message: str) -> None:
        self.lbl_camera_status.setText("Camera: error")
        self.banner.set_telemetry("ERROR")
        QtWidgets.QMessageBox.critical(self, "Camera error", message)
        self._stop_worker(wait=False)

    @QtCore.pyqtSlot()
    def _on_camera_finished(self) -> None:
        self.lbl_camera_status.setText("Camera: finished")
        self.banner.set_telemetry("IDLE")
        self.act_start.setEnabled(True)
        self.act_stop.setEnabled(False)
        self.act_restart.setEnabled(False)
        self.event_worker = None

    @QtCore.pyqtSlot(bool, str)
    def _on_motor_status(self, connected: bool, message: str) -> None:
        self.lbl_motor_status.setText(f"Motor: {message}")

    # -----------------------------------------------------------------------
    # Shutdown
    # -----------------------------------------------------------------------

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802 (Qt API)
        # Stop camera first (it may be holding the camera handle)
        self._stop_worker(wait=True)

        # Disconnect motor and stop worker thread
        try:
            if self.motor_worker.is_connected():
                self.motor_worker.request_disconnect()
            self.motor_worker.stop()
            self.motor_worker.wait(3000)
        except Exception:  # noqa: BLE001
            pass
        super().closeEvent(event)


# =============================================================================
# Entry point
# =============================================================================

def main() -> int:
    set_high_priority()

    app = pg.mkQApp("Vibration GUI")
    app.setStyle("Fusion")

    # Apply futuristic dark theme
    app.setStyleSheet(STYLESHEET)
    pg.setConfigOption('background', CLR_BG)
    pg.setConfigOption('foreground', CLR_TEXT)

    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
