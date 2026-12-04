"""
Duty: Source 3 hourly PM2.5 (fine dust) near each camera.
Run: python -m cctv.scrape.air_quality
Output: data/external/pm25_hourly.parquet
"""

import time

import pandas as pd

from cctv.scrape.common import (
    END_DATE, START_DATE, distance_km, get_json,
    load_cameras, save_raw_json, save_table
)

AIR4THAI_STATIONS_URL = "http://air4thai.pcd.go.th/services/getNewAQI_JSON.php"
AIR4THAI_HISTORY_URL = "http://air4thai.com/forweb/getHistoryData.php"
OPEN_METEO_AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

STATION_MARGIN_DEG = 0.05
PAUSE_SECONDS = 1

OUTPUT_COLUMNS = [
    "camera_id", "date", "hour", "pm25", "pm25_station",
    "station_distance_km", "pm25_source"
]


# Air4Thai

# Find stations within the camera area
def stations_near_cameras(stations_answer, cameras, margin=STATION_MARGIN_DEG):
    rows = []

    for station in stations_answer["stations"]:
        try:
            latitude = float(station["lat"])
            longitude = float(station["long"])
        except (KeyError, TypeError, ValueError):
            continue

        inside = (cameras["latitude"].min() - margin <= latitude <= cameras["latitude"].max() + margin
                  and cameras["longitude"].min() - margin <= longitude <= cameras["longitude"].max() + margin)
        
        if inside:
            rows.append({"station_id": station["stationID"], "latitude": latitude, "longitude": longitude})

    return pd.DataFrame(rows, columns=["station_id", "latitude", "longitude"])

# Fetch hourly PM2.5 from a station
def fetch_station_history(station_id):
    params = {
        "stationID": station_id,
        "param": "PM25",
        "type": "hr",
        "sdate": START_DATE,
        "edate": END_DATE,
        "stime": "00",
        "etime": "23",
    }

    return get_json(AIR4THAI_HISTORY_URL, params=params)

# Convert station readings to DataFrame
def parse_station_history(answer, station_id):
    rows = []

    for station in answer.get("stations", []):
        for reading in station.get("data", []):
            rows.append({"time": reading.get("DATETIMEDATA"), "pm25": reading.get("PM25")})

    table = pd.DataFrame(rows, columns=["time", "pm25"])
    table["time"] = pd.to_datetime(table["time"], errors="coerce")
    table["pm25"] = pd.to_numeric(table["pm25"], errors="coerce")

    # Treat negative readings as missing
    table.loc[table["pm25"] < 0, "pm25"] = float("nan")
    table = table.dropna(subset=["time"])

    return pd.DataFrame({
        "station_id": station_id,
        "date": table["time"].dt.date,
        "hour": table["time"].dt.hour,
        "pm25": table["pm25"],
    })

# Find the nearest station for each camera
def nearest_station_per_camera(cameras, stations):
    rows = []

    for camera in cameras.to_dict("records"):
        best_station, best_distance = None, None
        for station in stations.to_dict("records"):
            distance = distance_km(camera["latitude"], camera["longitude"],
                                   station["latitude"], station["longitude"])
            if best_distance is None or distance < best_distance:
                best_station, best_distance = station["station_id"], distance
        rows.append({"camera_id": camera["camera_id"], "pm25_station": best_station,
                     "station_distance_km": round(best_distance, 2)})
    return pd.DataFrame(rows)

# Build PM2.5 dataset from Air4Thai
def pm25_from_air4thai(cameras):
    stations_answer = get_json(AIR4THAI_STATIONS_URL)
    save_raw_json(stations_answer, "air4thai_stations.json")
    stations = stations_near_cameras(stations_answer, cameras)

    readings = []

    for station_id in stations["station_id"]:
        print(f"  station {station_id}...")
        try:
            answer = fetch_station_history(station_id)
        except Exception as error:  # one broken station should not stop the others
            print(f"Skipped station {station_id}: {error}")
            continue

        save_raw_json(answer, f"air4thai_{station_id}.json")
        readings.append(parse_station_history(answer, station_id))
        time.sleep(PAUSE_SECONDS)
        
    readings = pd.concat(readings, ignore_index=True) if readings else pd.DataFrame()

    # Keep stations with valid PM2.5 readings
    if readings.empty or readings["pm25"].notna().sum() == 0:
        raise RuntimeError("Air4Thai returned no PM2.5 readings for these dates")
    
    stations_with_data = readings.dropna(subset=["pm25"])["station_id"].unique()
    stations = stations[stations["station_id"].isin(stations_with_data)]

    nearest = nearest_station_per_camera(cameras, stations)
    table = nearest.merge(readings, left_on="pm25_station", right_on="station_id", how="left")

    table["pm25_source"] = "air4thai"

    return table[OUTPUT_COLUMNS]


# Open-Meteo

# Convert Open-Meteo readings to DataFrame
def parse_open_meteo_air(answer):
    times = pd.to_datetime(answer["hourly"]["time"])

    return pd.DataFrame({"date": times.date, "hour": times.hour, "pm25": answer["hourly"]["pm2_5"]})

# Use Open-Meteo as a backup source
def pm25_from_open_meteo(cameras):
    latitude = round(cameras["latitude"].mean(), 4)
    longitude = round(cameras["longitude"].mean(), 4)

    params = {"latitude": latitude, "longitude": longitude, "hourly": "pm2_5",
              "start_date": START_DATE, "end_date": END_DATE, "timezone": "Asia/Bangkok"}

    answer = get_json(OPEN_METEO_AIR_URL, params=params)
    save_raw_json(answer, "open_meteo_air.json")
    series = parse_open_meteo_air(answer)

    # # Assign the same hourly readings to every camera
    table = cameras[["camera_id"]].merge(series, how="cross")
    table["pm25_station"] = "open-meteo"
    table["station_distance_km"] = float("nan")
    table["pm25_source"] = "open-meteo"

    return table[OUTPUT_COLUMNS]


def main():
    cameras = load_cameras()

    try:
        table = pm25_from_air4thai(cameras)
    except Exception as error:
        print(f"Air4Thai failed: {error}")
        print("Using Open-Meteo instead")
        table = pm25_from_open_meteo(cameras)

    path = save_table(table, "pm25_hourly.parquet")

    # Summary
    print(f"Source: {table['pm25_source'].iloc[0]}")
    print(f"Rows: {len(table):,}")
    print(f"Missing: {table['pm25'].isna().sum():,}")

    if table["station_distance_km"].notna().any():
        median = table.drop_duplicates("camera_id")["station_distance_km"].median()
        print(f"Median station distance: {median:.1f} km")

    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
