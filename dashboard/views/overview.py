"""Page 1: Overview. Headline numbers, the camera map, and the busiest cameras."""

import pandas as pd
import plotly.express as px
import streamlit as st

import data
import theme


def render(rows):
    counted = data.counted_only(rows)
    theme.page_header("Overview", f"{rows['camera_id'].nunique()} BMA traffic cameras in Bangkok, "
                                  "every 10 minutes from 06:00 to 21:00")
    if counted.empty:
        st.warning("No data matches the current filters.")
        return

    kpi_strip(rows, counted)
    st.write("")

    cameras = data.per_camera(counted)
    left, right = st.columns([2, 1], gap="large")
    with left:
        theme.section("Average traffic per camera", "Dot colour and size = vehicles per frame.")
        st.plotly_chart(camera_map(cameras), width="stretch")
    with right:
        theme.section("Busiest cameras")
        busiest_table(cameras)
        theme.section("Cameras by daily pattern")
        st.plotly_chart(group_chart(cameras), width="stretch")

    theme.method_notes([
        f"**{theme.VEHICLES_LABEL}:** {theme.VEHICLES_HELP}",
        theme.adjustment_note(counted),
        f"**{theme.OCCUPANCY_LABEL}:** {theme.OCCUPANCY_HELP}",
        "**Weekend change** (weekend vs weekday) is a raw average difference, not controlled for camera "
        "or hour. Only one weekend is in the data.",
        "**Data coverage** is the share of 10-minute slots with a usable image. Slots without one are "
        "left out, never counted as zero traffic.",
        "Each camera sees a different length of road, so rankings compare what each camera sees, "
        "not the total traffic of a whole road.",
    ])


def kpi_strip(rows, counted):
    """Five headline numbers in one strip. All are computed from the filtered data."""
    by_hour = counted.groupby("hour")["vehicles_adjusted"].mean()
    by_day_type = counted.groupby("day_type")["vehicles_adjusted"].mean()
    coverage = len(counted) / len(rows) * 100

    if {"weekday", "weekend"} <= set(by_day_type.index):
        weekend_change = f"{(by_day_type['weekend'] / by_day_type['weekday'] - 1) * 100:+.0f}%"
    else:
        weekend_change = "—"  # needs both weekdays and weekend days in the filters

    with st.container(border=True, key="kpi"):
        cells = st.columns(5)
        cells[0].metric(theme.VEHICLES_LABEL, f"{counted['vehicles_adjusted'].mean():.1f}",
                        help=theme.VEHICLES_HELP)
        cells[1].metric("Peak hour", f"{by_hour.idxmax():02d}:00",
                        help="Hour with the highest average vehicles per frame.")
        cells[2].metric("Weekend change", weekend_change,
                        help="Weekend vs weekday, raw average. Needs both in the filters.")
        cells[3].metric(theme.OCCUPANCY_LABEL, f"{counted['congestion'].mean() * 100:.0f}%",
                        help=theme.OCCUPANCY_HELP)
        cells[4].metric("Data coverage", f"{coverage:.0f}%",
                        help="Share of 10-minute slots with a usable image.")


def camera_map(cameras):
    """All cameras on a basemap, coloured and sized by vehicles per frame."""
    figure = px.scatter_map(
        cameras, lat="latitude", lon="longitude",
        color="vehicles_adjusted", size="vehicles_adjusted", size_max=16,
        color_continuous_scale=theme.TRAFFIC_SCALE,
        hover_name="location_en",
        hover_data={"camera_id": True, "group": True, "vehicles_adjusted": ":.1f",
                    "congestion": ":.0%", "latitude": False, "longitude": False},
        labels={"vehicles_adjusted": theme.VEHICLES_LABEL, "congestion": theme.OCCUPANCY_LABEL,
                "camera_id": "Camera", "group": "Pattern"},
    )
    # centre the map half-way between the outermost cameras
    center = dict(lat=float((cameras["latitude"].min() + cameras["latitude"].max()) / 2),
                  lon=float((cameras["longitude"].min() + cameras["longitude"].max()) / 2))
    theme.style_map(figure, center=center, zoom=11.1, height=theme.MAP_HEIGHT)
    figure.update_layout(coloraxis_colorbar=dict(title="Veh/frame", thickness=12, len=0.6))
    return figure


def busiest_table(cameras):
    """Top 8 cameras as a simple table. st.table wraps long camera names onto a
    second line, so the full name is always readable."""
    top = cameras.nlargest(8, "vehicles_adjusted")
    names = top["location_en"].fillna("Camera " + top["camera_id"].astype(str))
    table = pd.DataFrame({"Camera": names.values, "Veh/frame": top["vehicles_adjusted"].values},
                         index=range(1, len(top) + 1))  # rank 1, 2, 3, ...
    st.table(table.style.format({"Veh/frame": "{:.1f}"}))


def group_chart(cameras):
    """How many cameras follow each daily pattern."""
    counts = cameras["group"].value_counts().reindex(data.GROUPS).dropna().reset_index()
    counts.columns = ["group", "cameras"]
    figure = px.bar(counts, x="cameras", y="group", orientation="h", color="group",
                    color_discrete_map=theme.GROUP_COLORS, text="cameras",
                    labels={"group": "", "cameras": "Cameras"})
    figure.update_layout(showlegend=False)
    return theme.style_chart(figure, height=170)
