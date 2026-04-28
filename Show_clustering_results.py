import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, OPTICS, SpectralClustering
from sklearn.preprocessing import StandardScaler

from bokeh.plotting import figure, output_file, show
from bokeh.layouts import row, column
from bokeh.models import ColumnDataSource, HoverTool, LinearColorMapper, ColorBar, LabelSet, Div
from bokeh.palettes import Turbo256, Greys256
import cv2



def process_and_cluster(data_2d, threshold=0.5, method='dbscan', **kwargs):
    coords_yx = np.argwhere(data_2d > threshold)

    if len(coords_yx) == 0:
        #print("Error: No data points found above the threshold.")
        return None, None, None

    #scaler = StandardScaler()
    #coords_scaled = scaler.fit_transform(coords_yx)

    if method == 'dbscan':
        model = DBSCAN(eps=kwargs.get('eps', 0.5),
                       min_samples=kwargs.get('min_samples', 5))
    elif method == 'optics':
        model = OPTICS(min_samples=kwargs.get('min_samples', 5),
                       xi=kwargs.get('xi', 0.05))
    elif method == 'spectral':
        model = SpectralClustering(n_clusters=kwargs.get('n_clusters', 3),
                                   affinity='nearest_neighbors',
                                   assign_labels='discretize')
    else:
        raise ValueError("Method must be 'dbscan', 'optics', or 'spectral'")

    labels = model.fit_predict(coords_yx)
    return coords_yx, labels, method


def visualize_results(raw_data_2d, coords_yx, labels, method_name, filename="clustering_inverted1.html"):
    output_file(filename)
    height, width = raw_data_2d.shape

    # --- 1. CALCULATE CLUSTER STATISTICS ---
    cluster_stats = []
    unique_labels = [l for l in np.unique(labels) if l != -1]  # Ignore noise (-1)

    for lab in unique_labels:
        mask = (labels == lab)
        cluster_points = coords_yx[mask]

        # y is index 0, x is index 1
        y_pts = cluster_points[:, 0]
        x_pts = cluster_points[:, 1]

        # Centers
        cx, cy = np.mean(x_pts), np.mean(y_pts)

        # Bounding Box
        min_x, max_x = np.min(x_pts), np.max(x_pts)
        min_y, max_y = np.min(y_pts), np.max(y_pts)
        w = max_x - min_x
        h = max_y - min_y


        cluster_stats.append({
            'label': str(lab),
            'cx': round(cx, 2),
            'cy': round(cy, 2),
            'pixel_sum': int(len(cluster_points)),
            'width': int(w),
            'height': int(h),
            'box_x': (min_x + max_x) / 2,  # Bokeh rects use center + dim
            'box_y': (min_y + max_y) / 2
        })

    # Create Dataframe and Print Table to Console
    df = pd.DataFrame(cluster_stats)
    print("\n--- Cluster Statistics ---")
    print(df[['label', 'cx', 'cy', 'pixel_sum', 'width', 'height']].to_string(index=False))

    # --- 2. PREPARE BOKEH DATA ---
    source = ColumnDataSource(data=dict(
        x=coords_yx[:, 1],
        y=coords_yx[:, 0],
        label=[str(l) for l in labels]
    ))

    stats_source = ColumnDataSource(df)

    palette = Turbo256
    colormap = {str(lab): palette[(i * 25) % 256] if lab != -1 else "#D3D3D3"
                for i, lab in enumerate(np.unique(labels))}
    source.data['color'] = [colormap[str(l)] for l in labels]

    y_range_inverted = (height, 0)
    x_range_standard = (0, width)

    # --- LEFT PLOT: Raw Data ---
    p1 = figure(title="Raw Data", width=width, height=height,
                x_range=x_range_standard, y_range=y_range_inverted)
    mapper = LinearColorMapper(palette=Greys256, low=raw_data_2d.min(), high=raw_data_2d.max())
    p1.image(image=[raw_data_2d], x=0, y=0, dw=width, dh=height, color_mapper=mapper)

    # --- RIGHT PLOT: Clustering + Bounding Boxes ---
    p2 = figure(title=f"Results: {method_name.upper()}", width=width, height=height,
                x_range=p1.x_range, y_range=p1.y_range)

    # Background reference image
    p2.image(image=[raw_data_2d], x=0, y=0, dw=width, dh=height, color_mapper=mapper, alpha=0.1)

    # Bounding Boxes
    p2.rect(x='box_x', y='box_y', width='width', height='height', source=stats_source,
            fill_alpha=0, line_color="red", line_width=3)

    # Cluster Centers (White Dots)
    p2.scatter(x='cx', y='cy', source=stats_source, size=10, color="white", marker="cross")

    # Labels for Centers
    labels_anno = LabelSet(x='cx', y='cy', text='label', level='glyph',
                           x_offset=5, y_offset=5, source=stats_source,
                           text_color="red", text_font_size="10pt")
    p2.add_layout(labels_anno)

    # Points
    scatter = p2.scatter('x', 'y', source=source, color='color', size=5, alpha=0.6)

    p2.add_tools(HoverTool(renderers=[scatter], tooltips=[("Cluster", "@label"), ("X,Y", "@x, @y")]))

    # --- 3. UI TABLE ---
    # Create a small HTML table to show on the page
    table_html = df[['label', 'cx', 'cy', 'pixel_sum', 'width', 'height']].to_html(classes='pure-table', index=False)
    div = Div(text=f"<h3>Cluster Metrics</h3>{table_html}", width=width * 15)

    layout = column(row(p1, p2), div)
    show(layout)


def get_cluster_bounding_boxes(freq_data, threshold=0.5, method='dbscan', eps=0.5, min_samples=5):
    """
    Cluster non-zero pixels in freq_data and return bounding boxes for each cluster.
    Similar to process_and_cluster from Show_clustering_results.py.
    Returns list of (x1, y1, x2, y2) for cv2.rectangle, or empty list if no clusters.
    """

    coords_yx, labels, _ = process_and_cluster(
        freq_data, threshold=threshold, method=method,
        eps=eps, min_samples=min_samples
    )
    if coords_yx is None:
        return []

    boxes = []
    num_points = 0
    unique_labels = [l for l in np.unique(labels) if l != -1]

    for lab in unique_labels:
        mask = (labels == lab)
        cluster_points = coords_yx[mask]
        #print(f"Cluster label: {lab}, number of points: {len(cluster_points)}")
        y_pts = cluster_points[:, 0]
        x_pts = cluster_points[:, 1]
        x1, x2 = int(np.min(x_pts)), int(np.max(x_pts))
        y1, y2 = int(np.min(y_pts)), int(np.max(y_pts))
        boxes.append((x1, y1, x2, y2))
        num_points = len(cluster_points)

    return boxes, num_points


def display_frequency_heatmap(freq_map, min_freq, max_freq):
        freq_data = np.array(freq_map, dtype=np.float64)
        zero_mask = freq_data == 0  # pixels with no vibration
        # Map non-zero values from [min_freq, max_freq] -> [1, 255] (reserve 0 for black)
        freq_clamped = np.clip(freq_data, min_freq, max_freq)
        freq_norm = np.where(
            zero_mask, 0,
            1 + (freq_clamped - min_freq) / (max_freq - min_freq) * 254
        ).astype(np.uint8)

        # Apply JET colormap then force zero-value pixels to black
        heatmap = cv2.applyColorMap(freq_norm, cv2.COLORMAP_JET)
        heatmap[zero_mask] = [0, 0, 0]

        # --- Build a colorbar on the right side ---
        bar_width = 40
        label_width = 80
        h = heatmap.shape[0]
        num_ticks = 8

        # Create the gradient strip (bottom = min, top = max)
        gradient = np.linspace(255, 1, h).astype(np.uint8).reshape(h, 1)
        gradient = np.tile(gradient, (1, bar_width))
        bar_colored = cv2.applyColorMap(gradient, cv2.COLORMAP_JET)

        # Create label area (black background)
        label_area = np.zeros((h, label_width, 3), dtype=np.uint8)

        # Draw tick marks and frequency labels
        for i in range(num_ticks):
            y = int(i * (h - 1) / (num_ticks - 1))
            freq_val = max_freq - i * (max_freq - min_freq) / (num_ticks - 1)
            cv2.line(bar_colored, (bar_width - 6, y), (bar_width - 1, y), (255, 255, 255), 1)
            cv2.putText(label_area, f"{freq_val:.0f} Hz", (4, y + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

        # Separator line between heatmap and colorbar
        separator = np.zeros((h, 2, 3), dtype=np.uint8)

        # Concatenate heatmap + separator + colorbar + labels
        display = np.hstack([heatmap, separator, bar_colored, label_area])
        return display


def display_frequency_heatmap_with_boxes(freq_map):

    freq_data = np.array(freq_map, dtype=np.float64)
    # Cluster freq_data and draw bounding boxes on detected objects
    try:
        boxes, num_points = get_cluster_bounding_boxes(freq_data)
        for (x1, y1, x2, y2) in boxes:
            #cv2.rectangle(freq_data, (x1, y1), (x2, y2), (0, 255, 0), 2)
            #print(f"Bounding box: ({x1}, {y1}, {x2}, {y2})")
            pass
        return boxes, num_points
    except Exception:
        return [], 

