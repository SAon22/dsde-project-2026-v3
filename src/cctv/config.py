# Shared pipeline configuration

from __future__ import annotations

import os
from datetime import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CCTV_DATA_DIR", PROJECT_ROOT / "data"))

RAW_DIR = DATA_DIR / "raw"
IMAGES_DIR = RAW_DIR / "cctv_images"
CAMERA_INFO_CSV = RAW_DIR / "cctv_info.csv"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"

# Capture schedule
CAPTURE_INTERVAL_MIN = 10
DAY_START = time(6, 0)
DAY_END = time(21, 0)

# Image size and placeholder detection
PLACEHOLDER_MAX_BYTES = 5_000
PLACEHOLDER_SIZE = (400, 266)
EXPECTED_SIZE = (352, 288)

# Dark image threshold (0-255)
DARK_MEAN_THRESHOLD = 60
