"""
Duty: calculate vehicle counts and road occupancy from YOLO detections.
Run: -
Output: -
"""

import pandas as pd

from cctv.detect.roi import get_roi, make_roi_mask

# COCO class IDs
YOLO_CLASS_NAMES = {
    0: "person", 
    1: "bicycle", 
    2: "car", 
    3: "motorcycle", 
    5: "bus", 7: "truck"
}

VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]
ALL_COUNTED = ["car", "motorcycle", "bus", "truck", "person"]

DEFAULT_CONFIDENCE = 0.25
MIN_BOX_HEIGHT = 6
RIDER_OVERLAP = 0.3

# Classify light levels using capture time
def time_of_day(timestamp):
    minutes = timestamp.hour * 60 + timestamp.minute

    if minutes < 18 * 60 + 15:
        return "day"
    if minutes < 19 * 60:
        return "dusk"
    return "night"

# Calculate the fraction of box_a covered by box_b
def overlap_ratio(box_a, box_b):
    overlap_width = min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])
    overlap_height = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])

    if overlap_width <= 0 or overlap_height <= 0:
        return 0.0
    
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])

    return (overlap_width * overlap_height) / area_a

# Check whether a person is riding a motorcycle or bicycle
def is_rider(person_box, two_wheeler_boxes):
    for wheel_box in two_wheeler_boxes:
        if overlap_ratio(person_box, wheel_box) >= RIDER_OVERLAP:
            return True
        
    return False

# Count objects and calculate road occupancy in one frame
def measure_frame(frame_boxes, roi_mask):
    height, width = roi_mask.shape
    inside = []

    # Keep boxes whose bottom center is inside the ROI
    for box in frame_boxes:
        bottom_middle_x = int(min(max((box["x1"] + box["x2"]) / 2, 0), width - 1))
        bottom_middle_y = int(min(max(box["y2"] - 1, 0), height - 1))

        if roi_mask[bottom_middle_y, bottom_middle_x]:
            inside.append(box)

    result = {name: 0 for name in ALL_COUNTED}

    two_wheelers = [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in inside if b["cls_name"] in ("motorcycle", "bicycle")]
    
    # Count vehicles and pedestrians
    for box in inside:
        name = box["cls_name"]
        if name in VEHICLE_CLASSES:
            result[name] += 1
        elif name == "person" and not is_rider((box["x1"], box["y1"], box["x2"], box["y2"]), two_wheelers):
            result["person"] += 1

    result["vehicles"] = sum(result[name] for name in VEHICLE_CLASSES)

    # Mark pixels covered by vehicle boxes without double counting
    covered = roi_mask.copy()
    covered[:, :] = False

    for box in inside:
        if box["cls_name"] in VEHICLE_CLASSES:
            top, bottom = int(max(box["y1"], 0)), int(min(box["y2"], height))
            left, right = int(max(box["x1"], 0)), int(min(box["x2"], width))
            covered[top:bottom, left:right] = True

    # Calculate the proportion of covered road pixels
    roi_pixels = roi_mask.sum()
    covered_roi_pixels = (covered & roi_mask).sum()
    result["congestion"] = float(covered_roi_pixels / roi_pixels) if roi_pixels > 0 else 0.0

    return result

# Calculate vehicle counts and road occupancy for all frames
def measure_all_frames(frames, boxes, rois, confidence=DEFAULT_CONFIDENCE, min_box_height=MIN_BOX_HEIGHT):
    # Filter boxes by confidence and height
    box_height = boxes["y2"] - boxes["y1"]
    good_boxes = boxes[(boxes["conf"] >= confidence) & (box_height >= min_box_height)]

    # Group detections by image path
    boxes_by_frame = {}

    for row in good_boxes.to_dict("records"):
        boxes_by_frame.setdefault(row["rel_path"], []).append(row)

    masks = {}
    rows = []

    for frame in frames.to_dict("records"):
        camera_id, width, height = int(frame["camera_id"]), int(frame["width"]), int(frame["height"])
        key = (camera_id, width, height)
        if key not in masks:
            masks[key] = make_roi_mask(get_roi(camera_id, rois), width, height)
        measured = measure_frame(boxes_by_frame.get(frame["rel_path"], []), masks[key])
        rows.append({**frame, **measured, "roi_is_fallback": camera_id not in rois})
        
    return pd.DataFrame(rows)
