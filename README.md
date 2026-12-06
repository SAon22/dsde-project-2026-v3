# BKK Traffic: Bangkok CCTV Image Analysis

Course project for 2110403 Data Science and Data Engineering (2026/1).
It turns raw BMA traffic-camera images (100 cameras, 25-31 Aug 2026, one image every 10 minutes
from 06:00 to 21:00) into structured data, adds external data, analyses spatial and temporal
traffic patterns, and presents them in a Streamlit dashboard.

## Project structure

| Stage | Folder | Output |
| --- | --- | --- |
| 1. Ingest + quality flags | `src/cctv/ingest` | `data/interim/manifest.parquet`, `coverage.parquet` |
| 2. Vehicle detection (YOLO) + final table | `src/cctv/detect` | `data/processed/traffic.parquet` |
| 3. External data (web APIs) | `src/cctv/scrape` | `data/external/` |
| 4. Join external data | `src/cctv/features` | `data/processed/traffic_enriched.parquet` |
| 5. Analysis | `notebooks/analysis.ipynb` | charts and findings |
| 6. Dashboard | `dashboard/` | Streamlit app (4 pages) |
| Tests | `tests/` | `pytest` |

Other files: `configs/roi.json` (road area drawn for each camera), `.streamlit/config.toml` (dashboard theme).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # GPU, see below
pip install -r requirements.txt
pip install -e .
```

Install PyTorch with CUDA first (check your CUDA version with `nvidia-smi`). To check the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Copy the dataset into `data/raw/` (see `data/README.md`). The data folder is not tracked by Git.

## How to run (in order)

### 1. Ingest and quality check

```bash
python -m cctv.ingest.manifest            # fast: file names + image headers
python -m cctv.ingest.manifest --pixels   # also brightness and frozen-frame detection
```

Each image is put in the 10-minute slot that its file-name time falls in (rounded down).

### 2. Vehicle detection

Pilot (run once, to choose the model and confidence):

```bash
python -m cctv.detect.yolo_runner        # quick pass: rank cameras by traffic
python -m cctv.detect.roi_tool           # draw the counting area (ROI) per camera
python -m cctv.detect.pilot sample       # pick 200 frames + hand-count sheet
python -m cctv.detect.pilot compare      # YOLO vs hand counts
```

Full run and final table:

```bash
python -m cctv.detect.yolo_runner --full   # yolo11m on every usable frame (~20 min on GPU, resumable)
python -m cctv.detect.build_traffic        # -> data/processed/traffic.parquet and traffic.csv
```

Pilot result (99 hand-counted frames, yolo11m at confidence 0.20): average error 1.8 vehicles per
frame, bias -0.25 overall, about -24% at night. `vehicles` is the raw YOLO count.
`vehicles_adjusted` is the adjusted vehicle count: the raw count multiplied by one correction
factor per light level (day / dusk / night, from the pilot), so daytime counts are adjusted too.

| File | What it does |
| --- | --- |
| `detect/roi.py` | load/save the counting area (ROI) per camera, fallback = bottom 60% |
| `detect/counting.py` | turn YOLO boxes into counts and road occupancy (`congestion` column) for each frame |
| `detect/frames.py` | load usable frames from the manifest, pick 1 per hour |
| `detect/yolo_runner.py` | run YOLO and save boxes (resumable), quick camera ranking |
| `detect/roi_tool.py` | click tool to draw ROIs |
| `detect/pilot.py` | sample pilot frames, compare YOLO with hand counts |
| `detect/build_traffic.py` | final table: counts per camera per 10-minute slot, with the light-level adjustment |

### 3. External data (3 sources via web APIs -> data/external/)

```bash
python -m cctv.scrape.weather       # Open-Meteo Archive API: hourly rain and temperature
python -m cctv.scrape.places        # OpenStreetMap Overpass API: places within 500 m of each camera
python -m cctv.scrape.air_quality   # Air4Thai PM2.5 (backup: Open-Meteo Air Quality API)
```

Each script saves the raw API answer in `data/external/raw/` and a clean table in `data/external/`:
`weather_hourly.parquet` (date, hour), `camera_places.parquet` (camera_id), `pm25_hourly.parquet` (camera_id, date, hour).

### 4. Join everything onto the traffic table (row count stays 63,700)

```bash
python -m cctv.features.join_external   # -> data/processed/traffic_enriched.parquet
```

### 5. Analysis

Open `notebooks/analysis.ipynb` in VS Code or Jupyter and run all cells. It covers hourly and
weekly patterns, the busiest cameras, a controlled rain comparison (same camera, same hour),
nearby places, and k-means groups of daily patterns (evening peak, morning peak, stable).

### 6. Dashboard

```bash
streamlit run dashboard/app.py
```

Opens at http://localhost:8501. Pages: Overview, Traffic Patterns, Camera Explorer (real frames
with the ROI and YOLO boxes; needs the images in `data/raw/`) and External Factors.
It reads `data/processed/traffic_enriched.parquet`, so run steps 1-4 first.

| File | What it does |
| --- | --- |
| `dashboard/app.py` | page setup, sidebar filters, navigation |
| `dashboard/data.py` | load the table, filters, k-means groups, controlled rain comparison |
| `dashboard/preview.py` | draw one frame with the ROI and boxes, recount with the pipeline's code |
| `dashboard/theme.py` | colours, labels, chart and map style |
| `dashboard/views/*.py` | one file per page |

### Tests

```bash
pytest
```

## Known data issues and limitations

- Some frames are blank white 400x266 placeholders (~1.4 KB) from failed captures, mostly 07:20-08:50.
- On 27 Aug about 15 frames are missing on most cameras (about 07:20-08:50).
- The on-screen clock on some cameras is wrong; use the timestamp in the file name.
- Missing or placeholder slots are "no data", never zero traffic (see `coverage.parquet`).
- Each camera sees a different length of road, so counts compare cameras, not whole roads.
- Road occupancy (`congestion` column) is the share of the ROI covered by bounding boxes. It is a rough
  proxy, not a direct measure of congestion or speed.
- Rain is one city-wide value, and rain can also make detection harder, so the rain comparison shows
  an association, not a cause.
- PM2.5 is a modelled city-wide estimate (Air4Thai had no history for these dates); context only.
- Only one week of data (one weekend).
