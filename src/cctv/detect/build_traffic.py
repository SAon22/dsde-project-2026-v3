"""
Duty: build final table for given data.
Run: python -m cctv.detect.build_traffic (after python -m cctv.detect.yolo_runner --full)
Output: data/processed/traffic.parquet (and .csv)
"""

import pandas as pd

from cctv import config
from cctv.detect.counting import ALL_COUNTED, measure_all_frames, time_of_day
from cctv.detect.frames import load_usable_frames
from cctv.detect.roi import load_rois
from cctv.detect.yolo_runner import FULL_RUN_MODEL, frames_done, load_saved_boxes

CONFIDENCE = 0.20
PILOT_SUMMARY = config.INTERIM_DIR / "pilot" / "compare_summary.csv"
COUNT_COLUMNS = ALL_COUNTED + ["vehicles", "congestion", "vehicles_adjusted"]

# Calculate YOLO count correction factors for day, dusk and night
def correction_factors(summary, model=FULL_RUN_MODEL, confidence=CONFIDENCE):
    rows = summary[(summary["model"] == model) & (summary["confidence"] == confidence)]
    factors = {}
    for row in rows.to_dict("records"):
        if row["light"] == "all":
            continue
        yolo_average = row["hand_vehicles_per_frame"] + row["bias_vehicles"]
        factors[row["light"]] = row["hand_vehicles_per_frame"] / yolo_average
    return factors

# Load correction factors from pilot results
def load_correction_factors():
    if not PILOT_SUMMARY.exists():
        print(f"Warning: {PILOT_SUMMARY} not found, vehicles_adjusted = vehicles")
        return {"day": 1.0, "dusk": 1.0, "night": 1.0}
    return correction_factors(pd.read_csv(PILOT_SUMMARY))

# Build the traffic dataset from coverage, vehicle counts and camera metadata
def build_table(coverage, measured, cameras, factors):
    # Merge vehicle counts and keep missing slots
    count_columns = ["rel_path"] + ALL_COUNTED + ["vehicles", "congestion"]
    table = coverage.merge(measured[count_columns], on="rel_path", how="left")

    # Extract time features
    table["date"] = table["slot"].dt.date
    table["hour"] = table["slot"].dt.hour
    table["weekday"] = table["slot"].dt.day_name()
    table["is_weekend"] = table["slot"].dt.dayofweek >= 5
    table["light"] = table["slot"].apply(time_of_day)

    # Adjust vehicle counts
    table["correction_factor"] = table["light"].map(factors).fillna(1.0)
    table["vehicles_adjusted"] = table["vehicles"] * table["correction_factor"]

    # Merge camera metadata
    camera_columns = ["camera_id", "location", "location_en", "location_detail_en", "latitude", "longitude"]
    table = table.merge(cameras[camera_columns], on="camera_id", how="left")

    # Reorder columns
    ordered = (
        ["camera_id", "location_en", "location", "location_detail_en", "latitude", "longitude",
         "slot", "date", "hour", "weekday", "is_weekend", "light", "status"]
        + ALL_COUNTED + ["vehicles", "vehicles_adjusted", "correction_factor", "congestion", "rel_path"]
    )
    return table[ordered].sort_values(["camera_id", "slot"]).reset_index(drop=True)

# Summary
def print_summary(table, factors):
    ok = table[table["status"] == "ok"]

    print(f"Total rows: {len(table):,}")
    print(f"Valid rows: {len(ok):,}")
    print(f"Missing rows: {len(table) - len(ok):,}")
    print(f"Correction factors: {factors}")
    
    print("\nAverage vehicle counts:")
    print(ok.groupby("light")[["vehicles", "vehicles_adjusted"]].mean().round(2))


def main():
    # Check YOLO results
    frames = load_usable_frames()
    done = frames_done("full", FULL_RUN_MODEL)
    not_done = frames[~frames["rel_path"].isin(done)]

    if len(not_done) > 0:
        raise SystemExit(f"Missing YOLO results: {len(not_done):,} frames")

    # Calculate vehicle counts and congestion
    boxes = load_saved_boxes("full", FULL_RUN_MODEL)
    measured = measure_all_frames(frames, boxes, load_rois(), confidence=CONFIDENCE)

    # Build traffic dataset
    coverage = pd.read_parquet(config.INTERIM_DIR / "coverage.parquet")
    cameras = pd.read_csv(config.CAMERA_INFO_CSV)
    factors = load_correction_factors()
    table = build_table(coverage, measured, cameras, factors)

    # Save dataset
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(config.PROCESSED_DIR / "traffic.parquet", index=False)
    table.to_csv(config.PROCESSED_DIR / "traffic.csv", index=False, encoding="utf-8-sig")

    print_summary(table, factors)
    print(f"\nWrote {config.PROCESSED_DIR / 'traffic.parquet'} and traffic.csv")


if __name__ == "__main__":
    main()
