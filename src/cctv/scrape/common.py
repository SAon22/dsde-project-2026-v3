"""Small helpers shared by the three scraping scripts.

Every script does the same three things:
  1. download JSON from a website (get_json)
  2. keep an exact copy of the answer in data/external/raw/ (save_raw_json),
     so we can show what the website returned and re-check it later
  3. save a clean table as Parquet in data/external/
"""

import json
import math

import pandas as pd
import requests

from cctv import config

# Some government websites (e.g. Air4Thai) send an incomplete SSL certificate chain.
# Python's own check then refuses to connect, but Windows can complete the chain itself.
# `truststore` makes Python use the operating system's certificate check instead.
# Security stays ON; we only change WHO does the check. Optional: skipped if not installed.
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

# The dates covered by the CCTV images.
START_DATE = "2026-08-25"
END_DATE = "2026-08-31"

RAW_JSON_DIR = config.EXTERNAL_DIR / "raw"

# Some websites refuse requests that have no name, so we send a generic one.
HEADERS = {"User-Agent": "dsde-student-project (course work, low volume)"}


def get_json(url, params=None, data=None, timeout=120):
    """Download a URL and return the JSON answer as Python dicts and lists.

    Use `params` for a normal GET request, or `data` for a POST request
    (the Overpass API wants its query sent as POST data).
    Stops with a clear error if the website answers with an error code.
    """
    if data is None:
        response = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
    else:
        response = requests.post(url, data=data, headers=HEADERS, timeout=timeout)
    response.raise_for_status()  # turns e.g. a 404 or 429 answer into an error
    return response.json()


def save_raw_json(answer, file_name):
    """Save the website's answer exactly as received, for checking later."""
    RAW_JSON_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_JSON_DIR / file_name
    with open(path, "w", encoding="utf-8") as file:
        json.dump(answer, file, ensure_ascii=False, indent=1)
    return path


def save_table(table, file_name):
    """Save a clean table to data/external/<file_name> and return the path."""
    config.EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    path = config.EXTERNAL_DIR / file_name
    table.to_parquet(path, index=False)
    return path


def load_cameras():
    """Read camera_id, latitude and longitude from cctv_info.csv."""
    cameras = pd.read_csv(config.CAMERA_INFO_CSV)
    return cameras[["camera_id", "latitude", "longitude"]]


def distance_km(lat1, lon1, lat2, lon2):
    """Straight-line distance in km between two points on Earth (haversine formula)."""
    earth_radius_km = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    a = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * earth_radius_km * math.asin(math.sqrt(a))
