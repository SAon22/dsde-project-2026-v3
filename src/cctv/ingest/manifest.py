"""
Duty: list every image and check its quality.
Run: python -m cctv.ingest.manifest (or python -m cctv.ingest.manifest --pixels)
Output: data/interim/manifest.parquet and data/interim/coverage.parquet
"""

import argparse
import hashlib
import re
import pandas as pd

from datetime import datetime
from pathlib import Path
from PIL import Image, ImageStat
from cctv import config

# Filename: camera_id_location_detail_YYYYMMDD_HHMMSS.jpg
# Location text may contain underscores and hyphens
FILENAME_PATTERN = re.compile(r"^(\d+)_(.+)_(\d{8})_(\d{6})\.jpe?g$", re.IGNORECASE)

# Extract camera ID, label and timestamp from filename
def parse_filename(name):
    match = FILENAME_PATTERN.match(name)
    if match is None:
        return None
    
    camera_id, label, date_text, time_text = match.groups()

    try:
        timestamp = datetime.strptime(date_text + time_text, "%Y%m%d%H%M%S")
    except ValueError:
        return None
    
    return int(camera_id), label, timestamp

# Read image size, brightness and file hash
def read_image_info(path, with_pixels):
    info = {"width": None, "height": None, "read_ok": True}

    try:
        with Image.open(path) as image:
            info["width"], info["height"] = image.size
            if with_pixels:
                grey = image.convert("L")
                info["mean_grey"] = ImageStat.Stat(grey).mean[0]  # 0 = black, 255 = white
                info["file_md5"] = hashlib.md5(path.read_bytes()).hexdigest()
    except Exception:
        info["read_ok"] = False

    return info

# Scan image files and build the image manifest
def scan_images(images_dir, with_pixels=False):
    rows = []

    for path in sorted(images_dir.glob("*/*")):
        if not path.is_file():
            continue

        parsed = parse_filename(path.name)
        row = {
            "folder_camera_id": int(path.parent.name) if path.parent.name.isdigit() else None,
            "camera_id": parsed[0] if parsed else None,
            "file_label": parsed[1] if parsed else None,
            "captured_at": parsed[2] if parsed else None,
            "rel_path": path.relative_to(images_dir).as_posix(),
            "bytes": path.stat().st_size,
            "parse_ok": parsed is not None,
        }
        row.update(read_image_info(path, with_pixels))
        rows.append(row)

    manifest = pd.DataFrame(rows)
    manifest["captured_at"] = pd.to_datetime(manifest["captured_at"])

    return manifest

# Check image quality and assign time slots
def add_quality_flags(manifest):
    m = manifest.sort_values(["camera_id", "captured_at"]).reset_index(drop=True)

    # Detect placeholder images
    tiny_file = m["bytes"] < config.PLACEHOLDER_MAX_BYTES
    placeholder_size = (m["width"] == config.PLACEHOLDER_SIZE[0]) & (m["height"] == config.PLACEHOLDER_SIZE[1])
    m["is_placeholder"] = tiny_file | placeholder_size

    # Check image resolution
    normal_size = (m["width"] == config.EXPECTED_SIZE[0]) & (m["height"] == config.EXPECTED_SIZE[1])
    m["other_resolution"] = ~m["is_placeholder"] & ~normal_size

    m["camera_mismatch"] = m["camera_id"] != m["folder_camera_id"]

    # Assign time slots and flag duplicates
    m["slot"] = m["captured_at"].dt.floor(f"{config.CAPTURE_INTERVAL_MIN}min")
    m["is_duplicate_slot"] = m.duplicated(subset=["camera_id", "slot"], keep="first")

    # Detect dark and frozen images
    if "mean_grey" in m.columns:
        m["is_dark"] = m["mean_grey"] < config.DARK_MEAN_THRESHOLD
        # Frozen = exactly the same file as the camera's previous real frame.
        m["is_frozen"] = False
        previous_md5 = {}

        for i, row in m.iterrows():
            if row["is_placeholder"] or not row["read_ok"] or row["is_duplicate_slot"]:
                continue
            if previous_md5.get(row["camera_id"]) == row["file_md5"]:
                m.at[i, "is_frozen"] = True
            previous_md5[row["camera_id"]] = row["file_md5"]

    # Mark valid images
    problem = m["is_placeholder"] | ~m["read_ok"] | ~m["parse_ok"] | m["is_duplicate_slot"]
    
    if "is_frozen" in m.columns:
        problem = problem | m["is_frozen"]
    m["is_valid"] = ~problem

    return m

# Build camera coverage and assign status to each time slot
def build_coverage(manifest):
    m = manifest[manifest["slot"].notna() & ~manifest["is_duplicate_slot"]]

    # Generate expected time slots
    all_slots = []
    for day in pd.date_range(m["slot"].min().normalize(), m["slot"].max().normalize(), freq="D"):
        start = day + pd.Timedelta(hours=config.DAY_START.hour, minutes=config.DAY_START.minute)
        end = day + pd.Timedelta(hours=config.DAY_END.hour, minutes=config.DAY_END.minute)
        all_slots += list(pd.date_range(start, end, freq=f"{config.CAPTURE_INTERVAL_MIN}min"))

    # Create the camera and time grid
    grid = pd.MultiIndex.from_product(
        [sorted(m["camera_id"].unique()), all_slots], names=["camera_id", "slot"]
    ).to_frame(index=False)

    columns = ["camera_id", "slot", "rel_path", "is_placeholder", "is_valid"]
    coverage = grid.merge(m[columns], on=["camera_id", "slot"], how="left")

    # Assign slot status
    coverage["status"] = "ok"
    has_file = coverage["rel_path"].notna()
    coverage.loc[has_file & (coverage["is_valid"] == False), "status"] = "invalid"
    coverage.loc[has_file & (coverage["is_placeholder"] == True), "status"] = "placeholder"
    coverage.loc[coverage["rel_path"].isna(), "status"] = "missing"

    return coverage[["camera_id", "slot", "status", "rel_path"]]

# Summary
def print_summary(manifest, coverage):
    print("Dataset summary")
    print(f"Files: {len(manifest):,}")
    print(f"Cameras: {manifest['camera_id'].nunique()}")
    print(f"Start: {manifest['captured_at'].min()}")
    print(f"End: {manifest['captured_at'].max()}")

    print("\nImage quality")
    print(f"Unparsed: {(~manifest['parse_ok']).sum()}")
    print(f"Unreadable: {(~manifest['read_ok']).sum()}")
    print(f"Placeholders: {manifest['is_placeholder'].sum()}")
    print(f"Duplicates: {manifest['is_duplicate_slot'].sum()}")
    print(f"Camera mismatch: {manifest['camera_mismatch'].sum()}")
    print(f"Other resolution: {manifest['other_resolution'].sum()}")

    if "is_frozen" in manifest.columns:
        print(f"Frozen: {manifest['is_frozen'].sum()}")
        print(f"Dark: {manifest['is_dark'].sum()}")

    print(f"Valid frames: {manifest['is_valid'].sum():,}")

    print("\nCoverage")
    print(coverage["status"].value_counts().to_string())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images-dir", type=Path, default=config.IMAGES_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.INTERIM_DIR)
    parser.add_argument("--pixels", action="store_true", help="also check brightness and frozen frames (slower)")
    args = parser.parse_args(argv)

    if not args.images_dir.is_dir():
        raise SystemExit(f"Images folder not found: {args.images_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = add_quality_flags(scan_images(args.images_dir, with_pixels=args.pixels))
    coverage = build_coverage(manifest)
    manifest.to_parquet(args.out_dir / "manifest.parquet", index=False)
    coverage.to_parquet(args.out_dir / "coverage.parquet", index=False)
    print_summary(manifest, coverage)
    print(f"\nWrote {args.out_dir / 'manifest.parquet'} and {args.out_dir / 'coverage.parquet'}")


if __name__ == "__main__":
    main()
