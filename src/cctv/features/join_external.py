"""Step E: add the scraped data to the traffic table.

Run (after build_traffic and the 3 scrape scripts):
  python -m cctv.features.join_external

Inputs:
  data/processed/traffic.parquet        one row per camera per 10-minute slot (63,700 rows)
  data/external/weather_hourly.parquet  date, hour  -> rain_mm, temperature_c, is_raining
  data/external/camera_places.parquet   camera_id   -> schools_500m, malls_markets_500m, ...
  data/external/pm25_hourly.parquet     camera_id, date, hour -> pm25, pm25_station
Output:
  data/processed/traffic_enriched.parquet (and .csv): same rows as traffic.parquet,
  plus the new columns. This is the file used for the analysis and the dashboard.

All joins are LEFT joins: every traffic row is kept even if no outside data matches
(those new columns are then empty), and the row count must not change.
"""

import pandas as pd

from cctv import config

TRAFFIC_FILE = config.PROCESSED_DIR / "traffic.parquet"
WEATHER_FILE = config.EXTERNAL_DIR / "weather_hourly.parquet"
PLACES_FILE = config.EXTERNAL_DIR / "camera_places.parquet"
PM25_FILE = config.EXTERNAL_DIR / "pm25_hourly.parquet"
OUTPUT_FILE = config.PROCESSED_DIR / "traffic_enriched.parquet"


def same_date_type(table):
    """Make the `date` column plain dates in every table, so the joins match."""
    table = table.copy()
    table["date"] = pd.to_datetime(table["date"]).dt.date
    return table


def weather_for_traffic_hours(weather):
    """Line up Open-Meteo's rain with the traffic hour it belongs to.

    Open-Meteo labels rain by the END of the hour: the value at 07:00 is the rain
    that fell from 06:00 to 07:00. Our traffic hour 6 means frames from 06:00 to 06:50,
    so it must get the value labelled 07:00. We therefore move each label back by 1 hour.
    (Hour 0 becomes -1 and simply matches nothing; cameras only run 06:00-21:00.)
    """
    weather = same_date_type(weather)
    weather["hour"] = weather["hour"] - 1
    return weather[["date", "hour", "rain_mm", "temperature_c", "is_raining"]]


def join_all(traffic, weather, places, pm25):
    """Add weather, places and PM2.5 to the traffic table with left joins."""
    table = same_date_type(traffic)
    table = table.merge(weather_for_traffic_hours(weather), on=["date", "hour"], how="left")
    table = table.merge(places, on="camera_id", how="left")
    pm25 = same_date_type(pm25)[["camera_id", "date", "hour", "pm25", "pm25_station"]]
    table = table.merge(pm25, on=["camera_id", "date", "hour"], how="left")

    # Safety check: a join with duplicate keys would silently create extra rows.
    if len(table) != len(traffic):
        raise ValueError(f"row count changed from {len(traffic)} to {len(table)}: duplicate keys?")
    return table


def print_match_report(table):
    """Show how many rows found each kind of outside data."""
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
