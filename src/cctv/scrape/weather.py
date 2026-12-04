"""Source 1: hourly rain and temperature for Bangkok from Open-Meteo.

Run:  python -m cctv.scrape.weather
Output: data/external/weather_hourly.parquet
        columns: date, hour, rain_mm, temperature_c, is_raining

Open-Meteo is free and needs no API key. Its weather grid is about 10 km wide,
so we ask for ONE point in the middle of the cameras: 100 points would mostly
return the same numbers.
"""

import pandas as pd

from cctv.scrape.common import (END_DATE, START_DATE, get_json, load_cameras,
                                save_raw_json, save_table)

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
RAIN_THRESHOLD_MM = 0.1  # an hour with more rain than this counts as "raining"


def fetch_weather(latitude, longitude):
    """Ask Open-Meteo for hourly rain and temperature, in Bangkok local time."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": "precipitation,temperature_2m",
        "timezone": "Asia/Bangkok",
    }
    return get_json(WEATHER_URL, params=params)


def parse_weather(answer):
    """Turn Open-Meteo's answer into a table with one row per hour.

    The answer looks like:
      {"hourly": {"time": ["2026-08-25T00:00", ...],
                  "precipitation": [0.0, ...],
                  "temperature_2m": [27.1, ...]}}
    """
    hourly = answer["hourly"]
    times = pd.to_datetime(hourly["time"])
    table = pd.DataFrame({
        "date": times.date,
        "hour": times.hour,
        "rain_mm": hourly["precipitation"],
        "temperature_c": hourly["temperature_2m"],
    })
    table["is_raining"] = table["rain_mm"] > RAIN_THRESHOLD_MM
    return table


def main():
    cameras = load_cameras()
    # The middle of all cameras = average latitude and longitude.
    latitude = round(cameras["latitude"].mean(), 4)
    longitude = round(cameras["longitude"].mean(), 4)
    print(f"Downloading hourly weather for {latitude}, {longitude} ({START_DATE} to {END_DATE})...")

    answer = fetch_weather(latitude, longitude)
    save_raw_json(answer, "open_meteo_weather.json")
    table = parse_weather(answer)
    path = save_table(table, "weather_hourly.parquet")

    # Quick check: is there enough rain during camera hours (06-21) to analyse?
    camera_hours = table[(table["hour"] >= 6) & (table["hour"] <= 21)]
    print(f"rows: {len(table)} hours")
    print(f"rainy hours between 06:00 and 21:00: {camera_hours['is_raining'].sum()} of {len(camera_hours)}")
    print("rain per day (mm):")
    print(table.groupby("date")["rain_mm"].sum().round(1).to_string())
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
