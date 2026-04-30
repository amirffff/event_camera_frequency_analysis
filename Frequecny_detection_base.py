# Copyright (c) Prophesee S.A. - All Rights Reserved
#
# Subject to Prophesee Metavision Licensing Terms and Conditions ("License T&C's").
# You may not use this file except in compliance with these License T&C's.
# A copy of these License T&C's is located in the "licensing" folder accompanying this file.

"""
Simple script to estimate the frequency of vibrating objects.
It will display a window with a visualization of the events, and
another with the frequency for pixels with periodic motion.
You can use it for example, with the file monitoring_40_50hz.raw
from Metavision Datasets that can be downloaded from our documentation.
"""

import numpy as np
import cv2
from collections import deque
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore
from sklearn.cluster import DBSCAN, OPTICS, SpectralClustering, HDBSCAN, Birch
from sklearn.preprocessing import StandardScaler

from metavision_core.event_io import EventsIterator
from metavision_core.event_io import LiveReplayEventsIterator, is_live_camera
from metavision_sdk_analytics import FrequencyMapAsyncAlgorithm
from metavision_sdk_analytics import DominantValueMapAlgorithm, HeatMapFrameGeneratorAlgorithm
from metavision_sdk_ui import EventLoop, BaseWindow, MTWindow, UIKeyEvent, UIAction
from metavision_sdk_core import PeriodicFrameGenerationAlgorithm, ColorPalette

from camera_biases import *
from aid_tools import set_high_priority, LatencyTracker
from Show_clustering_results import get_cluster_bounding_boxes

# =============================================================================
# Configuration - edit these variables to change behavior
# =============================================================================

# Base options
#EVENT_FILE_PATH = r"Y:\AmirF\Event_camera\Experiments\7_1_2026\200M_distance_Max_Mag.raw"
EVENT_FILE_PATH = ""  # Path to input event file (RAW or HDF5). Empty = camera live stream.
PROCESS_FROM = 0      # Start time to process events (in us)
PROCESS_TO = None     # End time to process events (in us), None = no limit

#delta_t for the events iterator
DELTA_T = 5e3

# Estimation mode options
MIN_FREQ = 10.0       # Minimum detected frequency (in Hz)
MAX_FREQ = 150.0      # Maximum detected frequency (in Hz)
FILTER_LENGTH = 20     # Number of successive periods to detect a vibration
MAX_PERIOD_DIFF = 1500  # Period stability threshold (in us) between two periods
UPDATE_FREQ_HZ = 10  # Update frequency of the algorithm (in Hz)
FREQ_PRECISION_HZ = 1.0  # Width of frequency bins in histogram (in Hz)
MIN_PIXEL_COUNT = 20  # Minimum pixels to consider a frequency "real" (not noise)

# Clustering for bounding boxes (objects from freq_data)
CLUSTER_THRESHOLD = 0          # Min frequency (Hz) to include pixel - 0 = any non-zero
CLUSTER_METHOD = 'dbscan'     # 'dbscan', 'optics', or 'spectral'
CLUSTER_EPS = 50              # DBSCAN: max distance between points (pixels)
CLUSTER_MIN_SAMPLES = 20      # Min points to form a cluster

# Outcome options
OUT_VIDEO = ""        # Path to output AVI file. Empty = no recording.

# Replay options
REPLAY_FACTOR = 1.0   # Replay speed (>1 = slow-motion, <1 = speed-up)
# Latency
ENABLE_LATENCY = True
PLOT_LATENCY = True

WINDOW_NAME = "Vibration estimation"
WINDOW_NAME_1 = "Event Frame"

# Camera Biases (only used when EVENT_FILE_PATH is empty, i.e. live camera)
# Set to True to apply custom biases from camera_biases.py when opening a live camera.
# The bias values themselves are configured in camera_biases.py (BIAS_DIFF, BIAS_DIFF_ON, etc.)
APPLY_BIASES_ON_LIVE_CAMERA = False




# Real-time plot options
ENABLE_REALTIME_PLOT = True
PLOT_BUFFER_SIZE = 100       # Number of samples to keep in deque
PLOT_UPDATE_INTERVAL = 6     # Update plot every N callbacks (25Hz / 4 = ~6 FPS plot updates)
MAX_TRACKED_OBJECTS = 3      # Maximum number of objects to track simultaneously


class RealtimeObjectPlotter:
    """High-performance real-time plotter for object tracking metrics using PyQtGraph."""
    
    def __init__(self, buffer_size=500, image_center=(0, 0), max_objects=3, update_interval=4):
        self.buffer_size = buffer_size
        self.cx_img, self.cy_img = image_center  # Image center for distance calculation
        self.max_objects = max_objects
        self.update_interval = update_interval
        self.callback_count = 0
        
        # Data buffers (deques) for time and each tracked object
        self.time_buffer = deque(maxlen=buffer_size)
        
        # Per-object buffers: list of dicts, each containing deques for metrics
        self.object_buffers = []
        for _ in range(max_objects):
            self.object_buffers.append({
                'cx': deque(maxlen=buffer_size),
                'cy': deque(maxlen=buffer_size),
                'area': deque(maxlen=buffer_size),
                'dist_from_center': deque(maxlen=buffer_size),
                'num_pixels': deque(maxlen=buffer_size),
            })
        
        # Object count buffer
        self.num_objects_buffer = deque(maxlen=buffer_size)

        # Number of pixels buffer
        self.num_pixels_buffer = deque(maxlen=buffer_size)
        
        # Initialize PyQtGraph (non-blocking)
        self.app = pg.mkQApp("Object Tracker")
        pg.setConfigOptions(antialias=False, useOpenGL=True)  # OpenGL for speed
        
        # Create window with subplots
        self.win = pg.GraphicsLayoutWidget(title="Real-Time Object Tracking")
        self.win.resize(1200, 800)
        self.win.show()
        
        # Colors for different objects
        self.colors = [(255, 100, 100), (100, 255, 100), (100, 100, 255)]
        
        # Create plots
        self._setup_plots()
        
    def _setup_plots(self):
        """Create all plot widgets."""
        # Row 1: Number of objects
        self.plot_num_obj = self.win.addPlot(title="Number of Objects")
        self.plot_num_obj.setLabel('left', 'Count')
        self.plot_num_obj.setLabel('bottom', 'Time (s)')
        self.plot_num_obj.showGrid(x=True, y=True, alpha=0.3)
        self.curve_num_obj = self.plot_num_obj.plot(pen=pg.mkPen('y', width=2))
        
        # Row 1: Distance from center
        self.plot_dist = self.win.addPlot(title="Distance from Center (px)")
        self.plot_dist.setLabel('left', 'Distance')
        self.plot_dist.setLabel('bottom', 'Time (s)')
        self.plot_dist.showGrid(x=True, y=True, alpha=0.3)
        self.plot_dist.addLegend()
        self.curves_dist = []
        for i in range(self.max_objects):
            curve = self.plot_dist.plot(pen=pg.mkPen(self.colors[i], width=2), name=f"Obj {i}")
            self.curves_dist.append(curve)
        
        self.win.nextRow()
        
        # Row 2: Centroid X
        self.plot_cx = self.win.addPlot(title="Centroid X (px)")
        self.plot_cx.setLabel('left', 'X')
        self.plot_cx.setLabel('bottom', 'Time (s)')
        self.plot_cx.showGrid(x=True, y=True, alpha=0.3)
        self.curves_cx = []
        for i in range(self.max_objects):
            curve = self.plot_cx.plot(pen=pg.mkPen(self.colors[i], width=2))
            self.curves_cx.append(curve)
        
        # Row 2: Centroid Y
        self.plot_cy = self.win.addPlot(title="Centroid Y (px)")
        self.plot_cy.setLabel('left', 'Y')
        self.plot_cy.setLabel('bottom', 'Time (s)')
        self.plot_cy.showGrid(x=True, y=True, alpha=0.3)
        self.curves_cy = []
        for i in range(self.max_objects):
            curve = self.plot_cy.plot(pen=pg.mkPen(self.colors[i], width=2))
            self.curves_cy.append(curve)
        
        self.win.nextRow()
        
        # Row 3: Box Area
        self.plot_area = self.win.addPlot(title="Box Area (px²)")
        self.plot_area.setLabel('left', 'Area')
        self.plot_area.setLabel('bottom', 'Time (s)')
        self.plot_area.showGrid(x=True, y=True, alpha=0.3)
        self.curves_area = []
        for i in range(self.max_objects):
            curve = self.plot_area.plot(pen=pg.mkPen(self.colors[i], width=2))
            self.curves_area.append(curve)

        # Row 4: Number of pixels
        self.plot_num_pixels = self.win.addPlot(title="Number of Pixels")
        self.plot_num_pixels.setLabel('left', 'Number of Pixels')
        self.plot_num_pixels.setLabel('bottom', 'Time (s)')
        self.plot_num_pixels.showGrid(x=True, y=True, alpha=0.3)
        self.curves_num_pixels = []
        for i in range(self.max_objects):
            curve = self.plot_num_pixels.plot(pen=pg.mkPen(self.colors[i], width=2))
            self.curves_num_pixels.append(curve)
        
        self.win.nextRow()

    def update(self, ts_us, boxes, num_pixels):
        """
        Update buffers with new data. Called every freq_map_cb.
        
        Args:
            ts_us: Timestamp in microseconds
            boxes: List of (x1, y1, x2, y2) bounding boxes
        """
        self.callback_count += 1
        ts_sec = ts_us / 1_000_000.0  # Convert to seconds
        
        self.time_buffer.append(ts_sec)
        self.num_objects_buffer.append(len(boxes))
        self.num_pixels_buffer.append(len(num_pixels))
        
        # Sort boxes by distance from center (closest first) for consistent tracking
        if boxes:
            boxes_with_dist = []
            for box in boxes:
                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                dist = np.sqrt((cx - self.cx_img)**2 + (cy - self.cy_img)**2)
                boxes_with_dist.append((dist, box))
            boxes_with_dist.sort(key=lambda x: x[0])
            boxes = [b[1] for b in boxes_with_dist]
        
        # Update each object slot
        for i in range(self.max_objects):
            buf = self.object_buffers[i]
            if i < len(boxes):
                x1, y1, x2, y2 = boxes[i]
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                w = x2 - x1
                h = y2 - y1
                area = w * h
                dist = np.sqrt((cx - self.cx_img)**2 + (cy - self.cy_img)**2)
                
                buf['cx'].append(cx)
                buf['cy'].append(cy)
                buf['area'].append(area)
                buf['dist_from_center'].append(dist)
                buf['num_pixels'].append(num_pixels[i])
            else:
                # No object in this slot — append NaN for gaps in plot
                buf['cx'].append(np.nan)
                buf['cy'].append(np.nan)
                buf['area'].append(np.nan)
                buf['dist_from_center'].append(np.nan)
                buf['num_pixels'].append(np.nan)
        
        # Update plots only every N callbacks
        if self.callback_count % self.update_interval == 0:
            self._refresh_plots()
    
    def _refresh_plots(self):
        """Refresh all plot curves with current buffer data."""
        t = np.array(self.time_buffer)
        if len(t) == 0:
            return
        
        # Number of objects
        self.curve_num_obj.setData(t, np.array(self.num_objects_buffer))
        
        # Per-object curves
        for i in range(self.max_objects):
            buf = self.object_buffers[i]
            self.curves_dist[i].setData(t, np.array(buf['dist_from_center']))
            self.curves_cx[i].setData(t, np.array(buf['cx']))
            self.curves_cy[i].setData(t, np.array(buf['cy']))
            self.curves_area[i].setData(t, np.array(buf['area']))
            self.curves_num_pixels[i].setData(t, np.array(buf['num_pixels']))
    
    def process_events(self):
        """Process Qt events — call this in the main loop to keep GUI responsive."""
        self.app.processEvents()
    
    def close(self):
        """Clean up."""
        self.win.close()



# ===============================================================================
set_high_priority()
#=================================================================================

def main():   
     # --- latency tracker -----------------------------------------------------
    latency_tracker = LatencyTracker(plot_on_exit=PLOT_LATENCY) if ENABLE_LATENCY else None

    """ Main """
    if PROCESS_TO is not None and PROCESS_FROM > PROCESS_TO:
        print(f"Invalid time interval: [{PROCESS_FROM}, {PROCESS_TO}]")
        return

        # Open camera with configured biases
    device = None
    if APPLY_BIASES_ON_LIVE_CAMERA and EVENT_FILE_PATH == "":
        # Open camera with configured biases, then pass the device to EventsIterator
        device = setup_camera_with_all_settings()
        mv_iterator = EventsIterator(
        input_path=device,
        start_ts=PROCESS_FROM,
        max_duration=PROCESS_TO - PROCESS_FROM if PROCESS_TO else None,
        delta_t=DELTA_T)
    else:
        mv_iterator = EventsIterator(
        input_path=EVENT_FILE_PATH, 
        start_ts=PROCESS_FROM,
        max_duration=PROCESS_TO - PROCESS_FROM if PROCESS_TO else None,
        delta_t=DELTA_T)
    # --- events iterator -----------------------------------------------------
    if REPLAY_FACTOR > 0 and not is_live_camera(EVENT_FILE_PATH):
        mv_iterator = LiveReplayEventsIterator(mv_iterator, replay_factor=REPLAY_FACTOR)
    height, width = mv_iterator.get_size()  # Camera Geometry


    # Frequency algorithm
    frequency_algo = FrequencyMapAsyncAlgorithm(width=width,
                                                height=height,
                                                filter_length=FILTER_LENGTH,
                                                min_freq=MIN_FREQ,
                                                max_freq=MAX_FREQ,
                                                diff_thresh_us=MAX_PERIOD_DIFF)
    frequency_algo.update_frequency = UPDATE_FREQ_HZ
    
    heat_map_generator = HeatMapFrameGeneratorAlgorithm(min_value=MIN_FREQ, 
                                                        max_value=MAX_FREQ, 
                                                        value_precision =FREQ_PRECISION_HZ, 
                                                        width=width, 
                                                        height=height, 
                                                        unit_str ="Hz")
    output_img = heat_map_generator.get_output_image()
    full_height = heat_map_generator.full_height
    full_width = heat_map_generator.full_width

    window = MTWindow(title="Vibration estimation", 
                      width=full_width, 
                      height=full_height,
                      mode=BaseWindow.RenderMode.BGR, 
                      open_directly=True)

    def keyboard_cb(key, scancode, action, mods):
        if action == UIAction.RELEASE and key in (UIKeyEvent.KEY_Q, UIKeyEvent.KEY_ESCAPE):
            window.set_close_flag()

    window.set_keyboard_callback(keyboard_cb)

    cx, cy = width // 2, height // 2   # center of sensor / frequency map area
    cross_len = 20

    # Pre-build coordinate grids once (reused every callback)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    
    # Real-time object plotter
    object_plotter = None
    if ENABLE_REALTIME_PLOT:
        object_plotter = RealtimeObjectPlotter(
            buffer_size=PLOT_BUFFER_SIZE,
            image_center=(cx, cy),
            max_objects=MAX_TRACKED_OBJECTS,
            update_interval=PLOT_UPDATE_INTERVAL
        )
    
    # Event Frame Generator
    event_frame_gen = PeriodicFrameGenerationAlgorithm(sensor_width=width, sensor_height=height, fps=25,
                                                           palette=ColorPalette.Dark)
    
    def freq_map_cb(ts, freq_map):
        if latency_tracker:
            latency_tracker.start_iteration()
        heat_map_generator.generate_bgr_heat_map(freq_map, output_img)

        # --- Red crosshair at image center ---
        cv2.line(output_img, (cx - cross_len, cy), (cx + cross_len, cy), (0, 0, 255), 2)
        cv2.line(output_img, (cx, cy - cross_len), (cx, cy + cross_len), (0, 0, 255), 2)
        
        # --- Clustering for bounding boxes (objects from freq_data) ---
        '''
        result = get_cluster_bounding_boxes(
            freq_map, threshold=CLUSTER_THRESHOLD, method=CLUSTER_METHOD,
            eps=CLUSTER_EPS, min_samples=CLUSTER_MIN_SAMPLES)
        if isinstance(result, tuple):
            boxes, num_pxl = result
        else:
            boxes = result if result else []
        '''
        # --- Get bounding boxes from the frequency map ---
        # Binarize the freq_map so that only values > CLUSTER_THRESHOLD are set to 1

        binary_map = (freq_map > CLUSTER_THRESHOLD).astype(np.uint8)
        coords_yx = np.argwhere(binary_map)
        if len(coords_yx) == 0:
            boxes = []
            num_pixels = []
        else:
            model = DBSCAN(eps=CLUSTER_EPS, min_samples=CLUSTER_MIN_SAMPLES)
            labels = model.fit_predict(coords_yx)
            boxes = []
            num_pixels = []
            for lab in np.unique(labels):
                if lab != -1:
                    mask = (labels == lab)
                    cluster_points = coords_yx[mask]
                    x1, x2 = int(np.min(cluster_points[:, 1])), int(np.max(cluster_points[:, 1]))
                    y1, y2 = int(np.min(cluster_points[:, 0])), int(np.max(cluster_points[:, 0]))
                    if len(cluster_points) > MIN_PIXEL_COUNT:
                        boxes.append((x1, y1, x2, y2))
                        num_pixels.append(len(cluster_points))
        
        #print(f"Number of pixels: {num_pixels}")
        #print(f"Bounding boxes: {boxes}")   
        # --- Draw bounding boxes on the output image ---
        
        for i, (x1, y1, x2, y2) in enumerate(boxes[:MAX_TRACKED_OBJECTS]):
            color = [(255, 100, 100), (100, 255, 100), (100, 100, 255)][i % 3]
            cv2.rectangle(output_img, (x1, y1), (x2, y2), color, 2)
            # Draw centroid
            cx_box, cy_box = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.circle(output_img, (cx_box, cy_box), 4, color, -1)
        
        window.show_async(output_img) 
        
        # --- Update real-time plotter ---
        
        if object_plotter is not None:
           object_plotter.update(ts, boxes, num_pixels)

        if latency_tracker:
            latency_tracker.end_iteration()
    #=================================================================================
    # Event frame generator callbackws
    #=================================================================================
    def on_cd_frame_cb(ts, cd_frame):
        cv2.imshow(WINDOW_NAME_1, cd_frame)
        cv2.waitKey(1)  # pump OpenCV GUI — called only at 25 FPS, not every 1ms chunk

    frequency_algo.set_output_callback(freq_map_cb)
    event_frame_gen.set_output_callback(on_cd_frame_cb)
    # Process events
    for evs in mv_iterator:
        EventLoop.poll_and_dispatch()
        frequency_algo.process_events(evs)
        event_frame_gen.process_events(evs)
        # Process PyQtGraph events (non-blocking)
        if object_plotter is not None:
            object_plotter.process_events()
        if window.should_close():
            break

    #window.destroy()
    cv2.destroyAllWindows()
    
    # Cleanup plotter
    if object_plotter is not None:
        object_plotter.close()
    
    if latency_tracker:
        latency_tracker.print_report()
        if latency_tracker.plot_on_exit:
            latency_tracker.plot_results()


if __name__ == "__main__":
    main()
