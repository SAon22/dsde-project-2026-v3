# data/

Not tracked by Git. Put the course dataset here so the layout is:

```
data/
├── raw/                 # never modified by code
│   ├── cctv_info.csv
│   └── cctv_images/<camera_id>/<camera_id>_<location>_<detail>_<YYYYMMDD>_<HHMMSS>.jpg
├── interim/
│   ├── detect/
│   └── pilot/
├── processed/
│   ├── traffic_enriched.csv
│   ├── traffic_enriched.parquet
│   ├── traffic.csv
│   └── traffic.parquet
└── external/
    ├── raw/
    ├── camera_places.parquet
    ├── pm25_hourly.parquet
    └── weather_hourly.parquet
```
