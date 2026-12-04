"""Data loading and processing for the dashboard."""

import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans

from cctv import config

DATA_FILE = config.PROCESSED_DIR / "traffic_enriched.parquet"
GROUPS = ["evening peak", "morning peak", "stable"]
NUMBER_OF_GROUPS = 3
HEAVY_RAIN_MM = 1.0


@st.cache_data
def load_table():
    table = pd.read_parquet(DATA_FILE)
    table["date"] = pd.to_datetime(table["date"]).dt.date
    table["day_type"] = table["is_weekend"].map({
        False: "weekday",
        True: "weekend"
    })

    # Classify weather by hourly rainfall
    table["weather"] = "light rain"
    table.loc[table["rain_mm"] == 0, "weather"] = "dry"
    table.loc[table["rain_mm"] >= HEAVY_RAIN_MM, "weather"] = "heavy rain"

    counted = table[table["vehicles"].notna()]
    return table.merge(camera_groups(counted), on="camera_id", how="left")


def camera_groups(counted):
    # Average vehicle count by camera and hour
    profile = counted.groupby(["camera_id", "hour"])["vehicles_adjusted"].mean().unstack("hour")

    profile = profile.fillna(profile.mean())

    # Normalize each camera by its daily average
    shape = profile.div(profile.mean(axis=1), axis=0)

    labels = KMeans(n_clusters=NUMBER_OF_GROUPS, n_init=10, random_state=0).fit_predict(shape)

    names = {}
    for label in set(labels):
        names[label] = name_for_curve(shape[labels == label].mean())

    return pd.DataFrame({
        "camera_id": shape.index, 
        "group": [names[label] for label in labels]
    })


def name_for_curve(curve):
    if curve.max() - curve.min() < 0.6:
        return "stable"
    if curve.idxmax() < 12:
        return "morning peak"
    return "evening peak"


def apply_filters(table, dates, day_type, hours, groups):
    rows = table[table["date"].between(dates[0], dates[1])
                 & table["hour"].between(hours[0], hours[1])
                 & table["group"].isin(groups)]
    
    if day_type == "Weekday":
        rows = rows[~rows["is_weekend"]]
    if day_type == "Weekend":
        rows = rows[rows["is_weekend"]]

    return rows


def counted_only(rows):
    # Missing counts do not mean zero traffic
    return rows[rows["vehicles"].notna()]


def per_camera(counted):
    # Keep cameras with missing location names
    return (counted.groupby(["camera_id", "location_en", "latitude", "longitude", "group"], dropna=False)
            [["vehicles_adjusted", "congestion"]].mean().reset_index())


def controlled_rain_comparison(counted):
    # Compare heavy rain and dry weather at the same camera and hour
    means = counted.groupby(["camera_id", "hour", "weather"])["vehicles_adjusted"].mean().unstack("weather")
    if "heavy rain" not in means or "dry" not in means:
        return None, None
    
    differences = (means["heavy rain"] - means["dry"]).dropna()

    if differences.empty:
        return None, None
    dry_level = means.loc[differences.index, "dry"].mean()
    summary = {
        "pairs": len(differences),
        "difference": differences.mean(),
        "percent": differences.mean() / dry_level * 100,
        "share_lower": (differences < 0).mean() * 100,
    }
    
    return differences, summary