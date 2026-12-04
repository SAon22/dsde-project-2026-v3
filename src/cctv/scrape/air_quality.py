"""Source 3: hourly PM2.5 (fine dust) near each camera.

Run:  python -m cctv.scrape.air_quality
Output: data/external/pm25_hourly.parquet
        columns: camera_id, date, hour, pm25, pm25_station, station_distance_km, pm25_source

Main source: Air4Thai, the Thai Pollution Control Department.
  1. Get the list of all stations and keep the ones near our cameras.
  2. Download hourly PM2.5 for 25-31 Aug from each of those stations.
  3. Give every camera the numbers of its NEAREST station that has data.

Backup source: if Air4Thai fails (website down, no history), we use the
Open-Meteo Air Quality API for one point in the middle of the cameras.
The script prints which source it used.
"""

import time

import pandas as pd

from cctv.scrape.common import (END_DATE, START_DATE, distance_km, get_json,
                                load_cameras, save_raw_json, save_table)

AIR4THAI_STATIONS_URL = "http://air4thai.pcd.go.th/services/getNewAQI_JSON.php"
AIR4THAI_HISTORY_URL = "http://air4thai.com/forweb/getHistoryData.php"
OPEN_METEO_AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

STATION_MARGIN_DEG = 0.05  # keep stations up to about 5 km outside the camera area
PAUSE_SECONDS = 1          # wait between requests so we do not overload the website

OUTPUT_COLUMNS = ["camera_id", "date", "hour", "pm25", "pm25_station",
                  "station_distance_km", "pm25_source"]


# ---------- Air4Thai ----------

def stations_near_cameras(stations_answer, cameras, margin=STATION_MARGIN_DEG):
    """Keep only the Air4Thai stations inside a box around the cameras.

    Each station in the answer looks like
      {"stationID": "02t", "nameEN": "...", "lat": "13.73", "long": "100.48", ...}
    (lat/long come as text, so we convert them to numbers).
    """
    rows = []
    for station in stations_answer["stations"]:
        try:
            latitude = float(station["lat"])
            longitude = float(station["long"])
        except (KeyError, TypeError, ValueError):
            continue  # station without a usable position
        inside = (cameras["latitude"].min() - margin <= latitude <= cameras["latitude"].max() + margin
                  and cameras["longitude"].min() - margin <= longitude <= cameras["longitude"].max() + margin)
        if inside:
            rows.append({"station_id": station["stationID"], "latitude": latitude, "longitude": longitude})
    return pd.DataFrame(rows, columns=["station_id", "latitude", "longitude"])


def fetch_station_history(station_id):
    """Ask Air4Thai for one station's hourly PM2.5 between START_DATE and END_DATE."""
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


def parse_station_history(answer, station_id):
    """Turn one station's answer into rows of station_id, date, hour, pm25.

    The answer looks like
      {"result": "OK", "stations": [{"stationID": "02t",
          "data": [{"DATETIMEDATA": "2026-08-25 01:00:00", "PM25": 15}, ...]}]}
    Missing readings can be empty or negative; we store them as empty (NaN).
    """
    rows = []
    for station in answer.get("stations", []):
        for reading in station.get("data", []):
            rows.append({"time": reading.get("DATETIMEDATA"), "pm25": reading.get("PM25")})
    table = pd.DataFrame(rows, columns=["time", "pm25"])
    table["time"] = pd.to_datetime(table["time"], errors="coerce")
    table["pm25"] = pd.to_numeric(table["pm25"], errors="coerce")
    table.loc[table["pm25"] < 0, "pm25"] = float("nan")
    table = table.dropna(subset=["time"])
    return pd.DataFrame({
        "station_id": station_id,
        "date": table["time"].dt.date,
        "hour": table["time"].dt.hour,
        "pm25": table["pm25"],
    })


def nearest_station_per_camera(cameras, stations):
    """For each camera, find the closest station and how far away it is (km)."""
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


def pm25_from_air4thai(cameras):
    """Main source: build the camera-by-hour PM2.5 table from Air4Thai."""
    print("Downloading the Air4Thai station list...")
    stations_answer = get_json(AIR4THAI_STATIONS_URL)
    save_raw_json(stations_answer, "air4thai_stations.json")
    stations = stations_near_cameras(stations_answer, cameras)
    print(f"{len(stations)} stations near the cameras")

    readings = []
    for station_id in stations["station_id"]:
        print(f"  station {station_id}...")
        try:
            answer = fetch_station_history(station_id)
        except Exception as error:  # one broken station should not stop the others
            print(f"    skipped ({error})")
            continue
        save_raw_json(answer, f"air4thai_{station_id}.json")
        readings.append(parse_station_history(answer, station_id))
        time.sleep(PAUSE_SECONDS)
    readings = pd.concat(readings, ignore_index=True) if readings else pd.DataFrame()

    # Only stations that really returned PM2.5 numbers can be "nearest".
    if readings.empty or readings["pm25"].notna().sum() == 0:
        raise RuntimeError("Air4Thai returned no PM2.5 readings for these dates")
    stations_with_data = readings.dropna(subset=["pm25"])["station_id"].unique()
    stations = stations[stations["station_id"].isin(stations_with_data)]
    print(f"{len(stations)} stations have PM2.5 data for {START_DATE} to {END_DATE}")

    nearest = nearest_station_per_camera(cameras, stations)
    table = nearest.merge(readings, left_on="pm25_station", right_on="station_id", how="left")
    table["pm25_source"] = "air4thai"
    return table[OUTPUT_COLUMNS]


# ---------- Open-Meteo backup ----------

def parse_open_meteo_air(answer):
    """Turn Open-Meteo's air-quality answer into rows of date, hour, pm25.

    The answer looks like {"hourly": {"time": ["2026-08-25T00:00", ...], "pm2_5": [12.3, ...]}}
    """
    times = pd.to_datetime(answer["hourly"]["time"])
    return pd.DataFrame({"date": times.date, "hour": times.hour, "pm25": answer["hourly"]["pm2_5"]})


def pm25_from_open_meteo(cameras):
    """Backup source: one PM2.5 series for the middle of the cameras, copied to every camera."""
    latitude = round(cameras["latitude"].mean(), 4)
    longitude = round(cameras["longitude"].mean(), 4)
    params = {"latitude": latitude, "longitude": longitude, "hourly": "pm2_5",
              "start_date": START_DATE, "end_date": END_DATE, "timezone": "Asia/Bangkok"}
    print(f"Downloading PM2.5 from Open-Meteo for {latitude}, {longitude}...")
    answer = get_json(OPEN_METEO_AIR_URL, params=params)
    save_raw_json(answer, "open_meteo_air.json")
    series = parse_open_meteo_air(answer)

    # Every camera gets the same hourly numbers (cross join).
    table = cameras[["camera_id"]].merge(series, how="cross")
    table["pm25_station"] = "open-meteo"
    table["station_distance_km"] = float("nan")
    table["pm25_source"] = "open-meteo"
    return table[OUTPUT_COLUMNS]


def main():
    cameras = load_cameras()
    try:
        table = pm25_from_air4thai(cameras)
    except Exception as error:  # any problem with Air4Thai -> use the backup
        print(f"Air4Thai did not work ({error}). Using the Open-Meteo backup instead.")
        table = pm25_from_open_meteo(cameras)

    path = save_table(table, "pm25_hourly.parquet")
    print(f"source used: {table['pm25_source'].iloc[0]}")
    print(f"rows: {len(table)} (camera x hour), PM2.5 missing in {table['pm25'].isna().sum()} rows")
    print(f"PM2.5 average {table['pm25'].mean():.1f}, min {table['pm25'].min():.1f}, max {table['pm25'].max():.1f}")
    if table["station_distance_km"].notna().any():
        print(f"camera to nearest station: median {table.drop_duplicates('camera_id')['station_distance_km'].median():.1f} km")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
