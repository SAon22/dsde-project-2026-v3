"""Page 3: Camera Explorer. One camera in detail: where it is, its numbers, and a frame
viewer that shows a real image with YOLO's detections, step by step through the day."""

from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from cctv.ingest.manifest import parse_filename

import data
import preview
import theme


def render(rows):
    theme.page_header("Camera Explorer", "One camera in detail, frame by frame")
    counted = data.counted_only(rows)
    if counted.empty:
        st.warning("No data matches the current filters.")
        return

    cameras = data.per_camera(counted).sort_values("vehicles_adjusted", ascending=False)
    names = {cid: (name if isinstance(name, str) else f"Camera {cid}")
             for cid, name in zip(cameras["camera_id"], cameras["location_en"])}

    rail, main = st.columns([1, 2.2], gap="large")
    with rail:
        camera_id = st.selectbox("Camera · busiest first", list(names),
                                 format_func=lambda cid: f"{cid} · {names[cid]}")
        camera_rows = rows[rows["camera_id"] == camera_id]
        camera_counted = data.counted_only(camera_rows)
        st.plotly_chart(locator_map(cameras, camera_id), width="stretch")
        camera_facts(camera_id, names[camera_id], camera_rows, camera_counted, counted)

    with main:
        theme.section("Frame viewer", "A real frame with the road area (ROI) and YOLO's boxes")
        frame = frame_viewer(camera_counted, camera_id)
        theme.section("Daily curve", "Vehicles per frame, average of the filtered days")
        st.plotly_chart(curve_chart(camera_counted, counted, frame), width="stretch")

    theme.method_notes([
        f"**{theme.VEHICLES_LABEL}:** {theme.VEHICLES_HELP}",
        theme.adjustment_note(counted),
        f"**{theme.OCCUPANCY_LABEL}:** {theme.OCCUPANCY_HELP}",
        "**Frame viewer:** the boxes come from the saved YOLO11m results and the count is recalculated with "
        "the pipeline's own code (same confidence, ROI and bottom-middle rule). Grey boxes were detected "
        "outside the road area and are not counted.",
        "**Pipeline check:** compares this recount with the value stored in traffic.parquet. It shows the "
        "dashboard and the pipeline agree; it does not measure how accurate YOLO is (accuracy was checked "
        "separately with the pilot hand count).",
        "**Time slot vs capture time:** each image is put in the 10-minute slot that its capture time falls in "
        "(capture time rounded down), so a 06:09 image belongs to the 06:00 slot. The capture time comes from "
        "the file name. The clock printed inside the image is the camera's own clock and can differ by a "
        "minute or so.",
        "**Daily pattern** is the camera's k-means group (see Traffic Patterns). **Coverage** is the share of "
        "this camera's 10-minute slots with a usable image.",
    ])


# ---------- left rail ----------

def locator_map(cameras, camera_id):
    """Small map: all cameras in grey, the selected one highlighted."""
    selected = cameras[cameras["camera_id"] == camera_id]
    figure = go.Figure()
    figure.add_trace(go.Scattermap(lat=cameras["latitude"], lon=cameras["longitude"], mode="markers",
                                   marker=dict(size=6, color=theme.NEUTRAL), hoverinfo="skip"))
    figure.add_trace(go.Scattermap(lat=selected["latitude"], lon=selected["longitude"], mode="markers",
                                   marker=dict(size=15, color=theme.ACCENT), hoverinfo="skip"))
    center = dict(lat=float(selected["latitude"].iloc[0]), lon=float(selected["longitude"].iloc[0]))
    theme.style_map(figure, center=center, zoom=12, height=240)
    figure.update_layout(showlegend=False)
    return figure


def camera_facts(camera_id, name, camera_rows, camera_counted, counted):
    """A compact list of facts about the selected camera."""
    info = camera_counted.iloc[0]
    average = camera_counted["vehicles_adjusted"].mean()
    difference = average - counted["vehicles_adjusted"].mean()
    peak = camera_counted.groupby("hour")["vehicles_adjusted"].mean().idxmax()
    coverage = len(camera_counted) / len(camera_rows) * 100

    facts = {
        "Camera": f"{camera_id}",
        "Location": name,
        "Direction": info["location_detail_en"] if isinstance(info["location_detail_en"], str) else "—",
        theme.VEHICLES_LABEL: f"{average:.1f} ({difference:+.1f} vs all)",
        "Peak hour": f"{peak:02d}:00",
        theme.OCCUPANCY_LABEL: f"{camera_counted['congestion'].mean() * 100:.0f}%",
        "Daily pattern": info["group"],
        "Coverage": f"{coverage:.0f}%",
    }
    st.markdown(facts_table(facts), unsafe_allow_html=True)

    st.markdown("**Within 500 m** (OpenStreetMap)")
    places = {"Schools": info["schools_500m"], "Malls / markets": info["malls_markets_500m"],
              "Hospitals": info["hospitals_500m"], "Rail / BTS / MRT": info["transit_500m"],
              "Bus stops": info["bus_stops_500m"]}
    st.markdown(facts_table(places), unsafe_allow_html=True)


def facts_table(facts):
    """HTML for a two-column list: grey label on the left, value on the right
    (styled by the .bkk-facts rules in theme.py)."""
    rows = "".join(f"<tr><td>{label}</td><td>{value}</td></tr>" for label, value in facts.items())
    return f"<table class='bkk-facts'>{rows}</table>"


# ---------- frame viewer ----------

def frame_viewer(camera_counted, camera_id):
    """Pick a day and a time (or step with the arrow buttons), then show that frame with
    the road area and YOLO's boxes next to its counts. Returns the selected frame."""
    frames = camera_counted.sort_values("slot")
    dates = sorted(frames["date"].unique())

    # Remember the chosen day/time in st.session_state. If the camera or filters change and the
    # remembered value no longer exists, start again from the first one.
    if st.session_state.get("viewer_day") not in dates:
        st.session_state["viewer_day"] = dates[0]
    day_picker, time_picker, back, forward = st.columns([1.5, 4, 0.5, 0.5], vertical_alignment="bottom")
    date = day_picker.selectbox("Day", dates, key="viewer_day", format_func=lambda d: d.strftime("%a %d %b"))

    times = list(frames.loc[frames["date"] == date, "slot"])
    if st.session_state.get("viewer_time") not in times:
        st.session_state["viewer_time"] = times[0]
    back.button("◀", on_click=step_frame, args=(times, -1), width="stretch", help="Previous frame")
    forward.button("▶", on_click=step_frame, args=(times, 1), width="stretch", help="Next frame")
    slot = time_picker.select_slider("Time slot", options=times, key="viewer_time",
                                     format_func=lambda s: s.strftime("%H:%M"))
    frame = frames[frames["slot"] == slot].iloc[0]

    image, measured = preview.detection_preview(frame["rel_path"], camera_id)
    picture, stats = st.columns([3, 1])
    with picture:
        if image is None:
            st.info("The image file is not on this computer (data/raw/cctv_images), so the frame cannot be "
                    "shown. The numbers on the right come from the saved results.")
        else:
            st.image(image, width="stretch")
            st.markdown(f"<div style='font-size:0.8rem;color:{theme.MUTED}'>{preview.legend_markdown()}</div>",
                        unsafe_allow_html=True)
    with stats:
        frame_stats(frame, measured)
    return frame


def step_frame(times, step):
    """Button callback: move the time slider one frame back (-1) or forward (+1)."""
    position = times.index(st.session_state["viewer_time"])
    st.session_state["viewer_time"] = times[min(max(position + step, 0), len(times) - 1)]


def frame_stats(frame, measured):
    """Counts for one frame. Uses the recalculated values when the image exists,
    otherwise the values stored in traffic.parquet."""
    counts = measured if measured is not None else frame
    # Note: no non-ASCII characters inside strftime formats (they fail on Windows).
    times = {"Time slot": f"{frame['slot']:%H:%M}", "Captured": capture_time(frame["rel_path"])}
    st.markdown(facts_table(times), unsafe_allow_html=True)
    st.metric("Vehicles counted", f"{counts['vehicles']:.0f}", help="Raw YOLO count inside the road area.")
    classes = {name: f"<span style='color:{color}'>■</span> {counts[name]:.0f}"
               for name, color in preview.CLASS_COLORS.items()}
    st.markdown(facts_table(classes), unsafe_allow_html=True)
    st.metric(theme.OCCUPANCY_LABEL, f"{counts['congestion'] * 100:.0f}%", help=theme.OCCUPANCY_HELP)
    adjusted = {"Adjusted count": f"{frame['vehicles_adjusted']:.1f}",
                "Light level": f"{frame['light']} (×{frame['correction_factor']:.2f})"}
    st.markdown(facts_table(adjusted), unsafe_allow_html=True)
    if measured is None:
        return
    same_count = measured["vehicles"] == frame["vehicles"]
    same_occupancy = abs(measured["congestion"] - frame["congestion"]) < 0.001
    if same_count and same_occupancy:
        st.caption(":material/check_circle: Pipeline check passed: the recount matches traffic.parquet "
                   "(consistency, not accuracy).")
    else:
        st.caption(f":material/warning: Pipeline check failed: traffic.parquet has {frame['vehicles']:.0f} "
                   "vehicles. Results may be out of date; re-run build_traffic.")


def capture_time(rel_path):
    """Time the image was saved, read from its file name with the pipeline's own parser."""
    parsed = parse_filename(Path(rel_path).name)
    if parsed is None:
        return "unknown"
    return f"{parsed[2]:%H:%M:%S}"


# ---------- daily curve ----------

def curve_chart(camera_counted, counted, frame):
    """This camera vs the average of all cameras, with a marker at the selected frame."""
    this_camera = camera_counted.groupby("hour")["vehicles_adjusted"].mean().rename("This camera")
    all_cameras = counted.groupby("hour")["vehicles_adjusted"].mean().rename("All cameras")
    lines = this_camera.to_frame().join(all_cameras, how="outer").reset_index()
    lines = lines.melt(id_vars="hour", var_name="series", value_name="value")
    figure = px.line(lines, x="hour", y="value", color="series",
                     color_discrete_map={"This camera": theme.ACCENT, "All cameras": theme.NEUTRAL},
                     markers=True, labels={"hour": "Hour of day", "value": theme.VEHICLES_LABEL, "series": ""})

    selected_time = frame["slot"].hour + frame["slot"].minute / 60
    figure.add_vline(x=selected_time, line_color=theme.TEXT, line_width=1, line_dash="dot")
    figure.add_scatter(x=[selected_time], y=[frame["vehicles_adjusted"]], mode="markers",
                       marker=dict(size=11, color=theme.TEXT), name="Selected frame")
    figure.update_xaxes(dtick=1)
    return theme.style_chart(figure)
