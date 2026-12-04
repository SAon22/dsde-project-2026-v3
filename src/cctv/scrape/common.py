"""
Duty: helpers shared by the three scraping scripts.
Run: -
Output: -
"""

import json
import math

import pandas as pd
import requests

from cctv import config

# Use system certificates for SSL verification
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

# Dataset date range
START_DATE = "2026-08-25"
END_DATE = "2026-08-31"

RAW_JSON_DIR = config.EXTERNAL_DIR / "raw"
HEADERS = {"User-Agent": "dsde-student-project (course work, low volume)"}

# Fetch JSON using GET or POST
def get_json(url, params=None, data=None, timeout=120):
    if data is None:
        response = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
    else:
        response = requests.post(url, data=data, headers=HEADERS, timeout=timeout)

    response.raise_for_status()
    return response.json()

# Save API response as JSON
def save_raw_json(answer, file_name):
    RAW_JSON_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_JSON_DIR / file_name

    with open(path, "w", encoding="utf-8") as file:
        json.dump(answer, file, ensure_ascii=False, indent=1)

    return path

# Save external data as Parquet
def save_table(table, file_name):
    config.EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    path = config.EXTERNAL_DIR / file_name
    table.to_parquet(path, index=False)
    return path

# Load camera coordinates
def load_cameras():
    cameras = pd.read_csv(config.CAMERA_INFO_CSV)
    return cameras[["camera_id", "latitude", "longitude"]]

# Calculate distance using the haversine formula
def distance_km(lat1, lon1, lat2, lon2):
    earth_radius_km = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    a = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    
    return 2 * earth_radius_km * math.asin(math.sqrt(a))
