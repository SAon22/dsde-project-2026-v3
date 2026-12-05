"""CCTV detection preview with bounding boxes and ROI."""

import streamlit as st
from PIL import Image, ImageDraw

from cctv import config
from cctv.detect.build_traffic import CONFIDENCE
from cctv.detect.counting import MIN_BOX_HEIGHT, VEHICLE_CLASSES, measure_frame
from cctv.detect.roi import get_roi, load_rois, make_roi_mask
from cctv.detect.yolo_runner import FULL_RUN_MODEL, load_saved_boxes

SCALE = 2

CLASS_COLORS = {
    "car": "#2563EB",
    "motorcycle": "#EA580C",
    "bus": "#0D9488",
    "truck": "#7C3AED"
}

OUTSIDE_COLOR = "#94A3B8"
ROI_COLOR = "#FACC15"


@st.cache_resource
def load_boxes():
    boxes = load_saved_boxes("full", FULL_RUN_MODEL)
    height = boxes["y2"] - boxes["y1"]

    # Use the same thresholds as the pipeline
    boxes = boxes[
        (boxes["conf"] >= CONFIDENCE)
        & (height >= MIN_BOX_HEIGHT)
    ].copy()

    boxes["rel_path"] = boxes["rel_path"].astype("category")
    return boxes


@st.cache_resource
def load_roi_polygons():
    return load_rois()


def touches_road(box, roi_mask):
    # Check if the bottom center of the box is inside the ROI
    height, width = roi_mask.shape

    x = (box["x1"] + box["x2"]) / 2
    y = box["y2"] - 1

    x = int(min(max(x, 0), width - 1))
    y = int(min(max(y, 0), height - 1))

    return bool(roi_mask[y, x])


def detection_preview(rel_path, camera_id):
    path = config.IMAGES_DIR / rel_path

    if not path.exists():
        return None, None

    image = Image.open(path).convert("RGB")
    width, height = image.size

    polygon = get_roi(camera_id, load_roi_polygons())
    roi_mask = make_roi_mask(polygon, width, height)

    boxes = load_boxes()
    frame_boxes = boxes[boxes["rel_path"] == rel_path].to_dict("records")
    measured = measure_frame(frame_boxes, roi_mask)

    # Enlarge the image for clearer bounding boxes
    preview = image.resize((width * SCALE, height * SCALE), Image.LANCZOS)
    draw = ImageDraw.Draw(preview)

    # Draw the ROI
    corners = [(x * width * SCALE, y * height * SCALE) for x, y in polygon]
    draw.line(corners + [corners[0]], fill=ROI_COLOR, width=3)

    # Draw vehicle boxes
    for box in frame_boxes:
        if box["cls_name"] not in VEHICLE_CLASSES:
            continue

        if touches_road(box, roi_mask):
            color = CLASS_COLORS[box["cls_name"]]
        else:
            color = OUTSIDE_COLOR

        coords = [
            box["x1"] * SCALE,
            box["y1"] * SCALE,
            box["x2"] * SCALE,
            box["y2"] * SCALE
        ]

        draw.rectangle(coords, outline=color, width=3)

    return preview, measured


def legend_markdown():
    parts = [
        f"<span style='color:{color}'>■</span> {name}"
        for name, color in CLASS_COLORS.items()
    ]

    parts.append(f"<span style='color:{OUTSIDE_COLOR}'>■</span> outside road area (not counted)")
    parts.append(f"<span style='color:{ROI_COLOR}'>■</span> road area (ROI)")

    return " &nbsp; ".join(parts)