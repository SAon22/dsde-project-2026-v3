"""
Duty: Load and select usable frames for YOLO detection.
Run: -
Output: -
"""

import pandas as pd

from cctv import config
from cctv.detect.counting import time_of_day

# Load usable frames from the manifest
def load_usable_frames():
    path = config.INTERIM_DIR / "manifest.parquet"

    if not path.exists():
        raise SystemExit(f"{path} not found. Run first: python -m cctv.ingest.manifest --pixels")
    
    manifest = pd.read_parquet(path)

    usable = manifest["read_ok"] & ~manifest["is_placeholder"] & ~manifest["is_duplicate_slot"]
    
    if "is_frozen" in manifest.columns:
        usable = usable & ~manifest["is_frozen"]
        
    frames = manifest[usable].copy()
    frames["light"] = frames["captured_at"].apply(time_of_day)

    return frames

# Select the first usable frame per camera per hour
def one_frame_per_hour(frames):
    frames = frames.sort_values("captured_at").copy()
    frames["hour"] = frames["captured_at"].dt.floor("h")

    return frames.drop_duplicates(subset=["camera_id", "hour"], keep="first")