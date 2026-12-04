"""
Duty: Source 1 hourly rain and temperature for Bangkok from Open-Meteo.
Run: python -m cctv.scrape.weather
Output: data/external/weather_hourly.parquet
"""

import pandas as pd

from cctv.scrape.common import (
    END_DATE, START_DATE, get_json, load_cameras,
    save_raw_json, save_table
)

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
RAIN_THRESHOLD_MM = 0.1

# Fetch hourly rain and temperature
def fetch_weather(latitude, longitude):
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": "precipitation,temperature_2m",
        "timezone": "Asia/Bangkok",
    }

    return get_json(WEATHER_URL, params=params)

# Convert weather data to DataFrame
def parse_weather(answer):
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

    # Use the average camera coordinates
    latitude = round(cameras["latitude"].mean(), 4)
    longitude = round(cameras["longitude"].mean(), 4)

    answer = fetch_weather(latitude, longitude)
    save_raw_json(answer, "open_meteo_weather.json")
    table = parse_weather(answer)
    path = save_table(table, "weather_hourly.parquet")

    # Summary
    camera_hours = table[(table["hour"] >= 6) & (table["hour"] <= 21)]
    
    print(f"Total hours: {len(table)}")
    print(f"Rainy hours: {camera_hours['is_raining'].sum()}/{len(camera_hours)}")
    print("\nDaily rainfall (mm):")
    print(table.groupby("date")["rain_mm"].sum().round(1).to_string())
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
