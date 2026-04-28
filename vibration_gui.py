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

import sys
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
        self.setStyleSheet("background-color: #101010; color: #c0c0c0;")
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

    @QtCore.pyqtSlot(int, list, list)
    def update_data(self, ts_us: int, boxes: list, num_pixels: list) -> None:
        self.callback_count += 1
        ts_sec = ts_us / 1_000_000.0

        self.time_buffer.append(ts_sec)
        self.num_objects_buffer.append(len(boxes))
        self.num_pixels_buffer.append(len(num_pixels))

        if boxes:
            boxes_with_dist = []
            for box in boxes:
                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                dist = np.sqrt((cx - self.cx_img) ** 2 + (cy - self.cy_img) ** 2)
                boxes_with_dist.append((dist, box))
            boxes_with_dist.sort(key=lambda x: x[0])
            boxes = [b[1] for b in boxes_with_dist]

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
                buf['num_pixels'].append(num_pixels[i] if i < len(num_pixels) else np.nan)
            else:
                buf['cx'].append(np.nan)
                buf['cy'].append(np.nan)
                buf['area'].append(np.nan)
                buf['dist_from_center'].append(np.nan)
                buf['num_pixels'].append(np.nan)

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

    def reset_buffers(self) -> None:
        self.time_buffer.clear()
        self.num_objects_buffer.clear()
        self.num_pixels_buffer.clear()
        for buf in self.object_buffers:
            for q in buf.values():
                q.clear()
        self.callback_count = 0


# =============================================================================
# Event-camera worker thread
# =============================================================================

class EventWorker(QtCore.QThread):
    """Runs the Metavision processing loop and emits frames as Qt signals."""

    vibration_ready = QtCore.pyqtSignal(np.ndarray, int, list, list)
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
                            boxes.append((x1, y1, x2, y2))
                            num_pixels.append(int(len(cluster_points)))

                for i, (x1, y1, x2, y2) in enumerate(boxes[:MAX_TRACKED_OBJECTS]):
                    color = [(255, 100, 100), (100, 255, 100), (100, 100, 255)][i % 3]
                    cv2.rectangle(output_img, (x1, y1), (x2, y2), color, 2)
                    cx_box, cy_box = (x1 + x2) // 2, (y1 + y2) // 2
                    cv2.circle(output_img, (cx_box, cy_box), 4, color, -1)

                self.vibration_ready.emit(output_img.copy(), int(ts), list(boxes), list(num_pixels))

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

    def _build_scanner_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        layout = QtWidgets.QGridLayout(w)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        def _add_spin(label: str, row: int, default: float, lo: float, hi: float, step: float = 1.0,
                      is_int: bool = False) -> QtWidgets.QAbstractSpinBox:
            layout.addWidget(QtWidgets.QLabel(label), row, 0)
            if is_int:
                sp = QtWidgets.QSpinBox()
                sp.setRange(int(lo), int(hi))
                sp.setSingleStep(int(step))
                sp.setValue(int(default))
            else:
                sp = QtWidgets.QDoubleSpinBox()
                sp.setRange(lo, hi)
                sp.setSingleStep(step)
                sp.setValue(default)
            layout.addWidget(sp, row, 1)
            return sp

        self.spin_yaw_min = _add_spin("Yaw min angle (deg)", 0, -90.0, -3600.0, 3600.0)
        self.spin_yaw_max = _add_spin("Yaw max angle (deg)", 1, +90.0, -3600.0, 3600.0)
        self.spin_pitch_min = _add_spin("Pitch min angle (deg)", 2, -45.0, -3600.0, 3600.0)
        self.spin_num_steps = _add_spin("Number of steps", 3, 5, 1, 255, step=1, is_int=True)
        self.spin_step_height = _add_spin("Steps height (deg)", 4, 5.0, 0.0, 360.0)
        self.spin_scan_speed = _add_spin("Scan speed (deg/s)", 5, 5.0, 0.0, 1000.0)

        layout.addWidget(QtWidgets.QLabel("Short path"), 6, 0)
        self.chk_short = QtWidgets.QCheckBox()
        layout.addWidget(self.chk_short, 6, 1)

        self.btn_apply_scan = QtWidgets.QPushButton("Apply scanner settings")
        self.btn_start_scan = QtWidgets.QPushButton("Start snake scan")
        self.btn_stop_scan = QtWidgets.QPushButton("Stop scan")
        layout.addWidget(self.btn_apply_scan, 7, 0, 1, 2)
        layout.addWidget(self.btn_start_scan, 8, 0)
        layout.addWidget(self.btn_stop_scan, 8, 1)

        layout.setRowStretch(9, 1)

        self.btn_apply_scan.clicked.connect(self._on_apply_scanner_settings)
        self.btn_start_scan.clicked.connect(self._on_start_scan)
        self.btn_stop_scan.clicked.connect(self._on_stop_scan)

        return w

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

        def _enqueue(name, fn):
            worker.submit(fn, name)

        _enqueue("scn_yaw_min", lambda: worker.axis(1).SCN_set_yaw_min_angle(yaw_min))
        _enqueue("scn_yaw_max", lambda: worker.axis(1).SCN_set_yaw_max_angle(yaw_max))
        _enqueue("scn_pitch_min", lambda: worker.axis(1).SCN_set_pitch_min_angle(pitch_min))
        _enqueue("scn_num_steps", lambda: worker.axis(1).SCN_set_num_steps(num_steps))
        _enqueue("scn_step_height", lambda: worker.axis(1).SCN_set_steps_height(step_h))
        _enqueue("scn_scan_speed", lambda: worker.axis(1).SCN_set_scan_speed(scan_v))
        _enqueue("scn_short_path", lambda: worker.axis(1).SCN_Set_short_path(short_p))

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
        # Vertical splitter: top = images, bottom = plot panel
        v_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)

        # Horizontal splitter for the two image panels
        h_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)

        # Vibration estimation group
        vib_group = QtWidgets.QGroupBox(WINDOW_NAME)
        vib_layout = QtWidgets.QVBoxLayout(vib_group)
        vib_layout.setContentsMargins(4, 4, 4, 4)
        self.vib_view = ImageView("Waiting for vibration map …")
        vib_layout.addWidget(self.vib_view)

        # Event Frame group
        evf_group = QtWidgets.QGroupBox(WINDOW_NAME_1)
        evf_layout = QtWidgets.QVBoxLayout(evf_group)
        evf_layout.setContentsMargins(4, 4, 4, 4)
        self.evf_view = ImageView("Waiting for event frame …")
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

        self.setCentralWidget(v_split)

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
        if self.plot_panel is not None:
            self.plot_panel.reset_buffers()
        self.vib_view.clear_view()
        self.evf_view.clear_view()
        self._spawn_worker()

    # -----------------------------------------------------------------------
    # Worker lifecycle
    # -----------------------------------------------------------------------

    def _spawn_worker(self) -> None:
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
        self.lbl_camera_status.setText("Camera: starting …")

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

    # -----------------------------------------------------------------------
    # Worker -> UI signal handlers
    # -----------------------------------------------------------------------

    @QtCore.pyqtSlot(np.ndarray, int, list, list)
    def _on_vibration_ready(self, img: np.ndarray, ts: int, boxes: list, num_pixels: list) -> None:
        self.vib_view.update_frame(img)
        if self.plot_panel is not None:
            self.plot_panel.update_data(ts, boxes, num_pixels)

    @QtCore.pyqtSlot(int, int)
    def _on_sensor_size(self, width: int, height: int) -> None:
        if self.plot_panel is not None:
            self.plot_panel.set_image_center(width // 2, height // 2)
        self.lbl_camera_status.setText(f"Camera: running ({width}x{height})")

    @QtCore.pyqtSlot(str)
    def _on_camera_status(self, message: str) -> None:
        self.lbl_camera_status.setText(f"Camera: {message}")

    @QtCore.pyqtSlot(str)
    def _on_camera_error(self, message: str) -> None:
        self.lbl_camera_status.setText("Camera: error")
        QtWidgets.QMessageBox.critical(self, "Camera error", message)
        self._stop_worker(wait=False)

    @QtCore.pyqtSlot()
    def _on_camera_finished(self) -> None:
        self.lbl_camera_status.setText("Camera: finished")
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

    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
