"""
Duty: join given and external data
Run: python -m cctv.features.join_external (after build_traffic and the 3 scrape scripts)
Output: data/processed/traffic_enriched.parquet (and .csv)
"""

import pandas as pd

from cctv import config

TRAFFIC_FILE = config.PROCESSED_DIR / "traffic.parquet"
WEATHER_FILE = config.EXTERNAL_DIR / "weather_hourly.parquet"
PLACES_FILE = config.EXTERNAL_DIR / "camera_places.parquet"
PM25_FILE = config.EXTERNAL_DIR / "pm25_hourly.parquet"
OUTPUT_FILE = config.PROCESSED_DIR / "traffic_enriched.parquet"

# Convert date column to a consistent format
def same_date_type(table):
    table = table.copy()
    table["date"] = pd.to_datetime(table["date"]).dt.date
    return table

# Align weather data with traffic hours
def weather_for_traffic_hours(weather):
    weather = same_date_type(weather)
    weather["hour"] = weather["hour"] - 1
    return weather[["date", "hour", "rain_mm", "temperature_c", "is_raining"]]

# Merge traffic data with weather, places and PM2.5
def join_all(traffic, weather, places, pm25):
    table = same_date_type(traffic)
    table = table.merge(weather_for_traffic_hours(weather), on=["date", "hour"], how="left")
    table = table.merge(places, on="camera_id", how="left")
    pm25 = same_date_type(pm25)[["camera_id", "date", "hour", "pm25", "pm25_station"]]
    table = table.merge(pm25, on=["camera_id", "date", "hour"], how="left")

    # Check for extra rows after merging
    if len(table) != len(traffic):
        raise ValueError(f"row count changed from {len(traffic)} to {len(table)}: duplicate keys?")
    return table

# Summary
def print_match_report(table):
    total = len(table)
    for column in ["rain_mm", "schools_500m", "pm25"]:
        matched = table[column].notna().sum()
        print(f"  {column:<14} found for {matched:,} of {total:,} rows ({matched / total:.0%})")


def main():
    traffic = pd.read_parquet(TRAFFIC_FILE)
    weather = pd.read_parquet(WEATHER_FILE)
    places = pd.read_parquet(PLACES_FILE)
    pm25 = pd.read_parquet(PM25_FILE)

    table = join_all(traffic, weather, places, pm25)
    print(f"rows: {len(table):,} (same as traffic.parquet)")
    print_match_report(table)

    table.to_parquet(OUTPUT_FILE, index=False)
    table.to_csv(OUTPUT_FILE.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    print(f"Wrote {OUTPUT_FILE} and traffic_enriched.csv")


if __name__ == "__main__":
    main()
