"""Tests for the scraping scripts.

They use small, hand-written copies of what each website answers, so they run
without internet and check only OUR code (parsing and counting).
"""

import math

import pandas as pd

from cctv.scrape.air_quality import (nearest_station_per_camera, parse_open_meteo_air,
                                     parse_station_history, stations_near_cameras)
from cctv.scrape.common import distance_km
from cctv.scrape.places import category_of, count_places_near, parse_places
from cctv.scrape.weather import parse_weather


def test_distance_km_one_degree_latitude_is_about_111_km():
    assert abs(distance_km(13.0, 100.0, 14.0, 100.0) - 111.2) < 0.5


def test_parse_weather():
    answer = {"hourly": {
        "time": ["2026-08-25T07:00", "2026-08-25T08:00"],
        "precipitation": [0.0, 2.5],
        "temperature_2m": [27.0, 26.1],
    }}
    table = parse_weather(answer)
    assert list(table["hour"]) == [7, 8]
    assert list(table["is_raining"]) == [False, True]
    assert str(table["date"].iloc[0]) == "2026-08-25"


def test_category_of():
    assert category_of({"amenity": "school"}) == "schools"
    assert category_of({"shop": "mall"}) == "malls_markets"
    assert category_of({"railway": "station"}) == "transit"
    assert category_of({"amenity": "cafe"}) is None


def test_parse_places_uses_center_for_buildings():
    answer = {"elements": [
        {"type": "node", "lat": 13.75, "lon": 100.50, "tags": {"highway": "bus_stop"}},
        {"type": "way", "center": {"lat": 13.76, "lon": 100.51}, "tags": {"shop": "mall"}},
        {"type": "node", "lat": 13.77, "lon": 100.52, "tags": {"amenity": "cafe"}},  # not ours
    ]}
    places = parse_places(answer)
    assert list(places["category"]) == ["bus_stops", "malls_markets"]
    assert places["latitude"].iloc[1] == 13.76


def test_count_places_near_uses_500_m():
    cameras = pd.DataFrame({"camera_id": [1], "latitude": [13.7500], "longitude": [100.5000]})
    places = pd.DataFrame({
        "category": ["schools", "schools", "bus_stops"],
        "latitude": [13.7520, 13.7600, 13.7500],   # ~220 m, ~1.1 km, 0 m away
        "longitude": [100.5000, 100.5000, 100.5000],
    })
    counts = count_places_near(cameras, places).iloc[0]
    assert counts["schools_500m"] == 1
    assert counts["bus_stops_500m"] == 1
    assert counts["hospitals_500m"] == 0


def test_stations_near_cameras_drops_far_and_broken_stations():
    cameras = pd.DataFrame({"camera_id": [1, 2], "latitude": [13.70, 13.80], "longitude": [100.50, 100.60]})
    answer = {"stations": [
        {"stationID": "near", "lat": "13.75", "long": "100.55"},
        {"stationID": "chiangmai", "lat": "18.79", "long": "98.98"},
        {"stationID": "broken", "lat": "", "long": "100.5"},
    ]}
    stations = stations_near_cameras(answer, cameras)
    assert list(stations["station_id"]) == ["near"]


def test_parse_station_history_marks_bad_readings_empty():
    answer = {"result": "OK", "stations": [{"stationID": "02t", "data": [
        {"DATETIMEDATA": "2026-08-25 08:00:00", "PM25": 15},
        {"DATETIMEDATA": "2026-08-25 09:00:00", "PM25": -1},
        {"DATETIMEDATA": "2026-08-25 10:00:00", "PM25": None},
    ]}]}
    table = parse_station_history(answer, "02t")
    assert list(table["hour"]) == [8, 9, 10]
    assert table["pm25"].iloc[0] == 15
    assert math.isnan(table["pm25"].iloc[1])
    assert math.isnan(table["pm25"].iloc[2])


def test_nearest_station_per_camera():
    cameras = pd.DataFrame({"camera_id": [1], "latitude": [13.75], "longitude": [100.50]})
    stations = pd.DataFrame({"station_id": ["far", "close"],
                             "latitude": [13.90, 13.76], "longitude": [100.50, 100.50]})
    nearest = nearest_station_per_camera(cameras, stations).iloc[0]
    assert nearest["pm25_station"] == "close"
    assert nearest["station_distance_km"] < 2


def test_parse_open_meteo_air():
    answer = {"hourly": {"time": ["2026-08-25T06:00"], "pm2_5": [11.0]}}
    table = parse_open_meteo_air(answer)
    assert table.iloc[0]["hour"] == 6
    assert table.iloc[0]["pm25"] == 11.0
