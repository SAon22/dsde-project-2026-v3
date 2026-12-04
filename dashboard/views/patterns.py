"""Page 2: Traffic Patterns. When traffic is high, and which daily patterns cameras follow."""

import plotly.express as px
import streamlit as st

import data
import theme


def render(rows):
    theme.page_header("Traffic Patterns", "How traffic changes over the day and the week")
    counted = data.counted_only(rows)
    if counted.empty:
        st.warning("No data matches the current filters.")
        return

    left, right = st.columns(2, gap="large")
    with left:
        theme.section("Hourly profile", "Vehicles per frame, weekdays vs weekend")
        st.plotly_chart(hourly_chart(counted), width="stretch")
    with right:
        theme.section("Day × hour", "Darker = more vehicles per frame")
        st.plotly_chart(heatmap_chart(counted), width="stretch")

    left, right = st.columns(2, gap="large")
    with left:
        theme.section("Daily patterns (k-means groups)", "1.0 = the camera's own average")
        st.plotly_chart(group_shapes_chart(counted), width="stretch")
    with right:
        theme.section("Raw vs adjusted vehicle counts", "Vehicles per frame by light level")
        st.plotly_chart(light_chart(counted), width="stretch")

    theme.method_notes([
        f"**{theme.VEHICLES_LABEL}:** {theme.VEHICLES_HELP}",
        "**Daily patterns:** each camera's hourly curve is divided by its own average, so the shape is "
        "compared, not the size. K-means (3 groups) puts similar shapes together, and each group is "
        "named after its average curve.",
        theme.adjustment_note(counted),
        "Light level comes from the clock (day before 18:15, dusk until 19:00, night after), as in the pipeline.",
    ])


def hourly_chart(counted):
    """One line per day type."""
    data_by_hour = counted.groupby(["hour", "day_type"])["vehicles_adjusted"].mean().reset_index()
    figure = px.line(data_by_hour, x="hour", y="vehicles_adjusted", color="day_type", markers=True,
                     color_discrete_map=theme.DAY_TYPE_COLORS,
                     labels={"hour": "Hour of day", "vehicles_adjusted": theme.VEHICLES_LABEL})
    figure.update_xaxes(dtick=1)
    return theme.style_chart(figure)


def heatmap_chart(counted):
    """Weekday x hour grid of average vehicles per frame."""
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    grid = counted.groupby(["weekday", "hour"])["vehicles_adjusted"].mean().unstack("hour")
    grid = grid.reindex([day for day in day_order if day in grid.index])
    figure = px.imshow(grid, aspect="auto", color_continuous_scale=theme.TRAFFIC_SCALE,
                       labels={"x": "Hour of day", "y": "", "color": "Veh/frame"})
    figure.update_xaxes(dtick=1)
    figure.update_layout(coloraxis_colorbar=dict(thickness=12))
    return theme.style_chart(figure)


def group_shapes_chart(counted):
    """Average normalised daily curve of each group."""
    profile = counted.groupby(["camera_id", "hour"])["vehicles_adjusted"].mean().unstack("hour")
    shape = profile.div(profile.mean(axis=1), axis=0)
    shape["group"] = counted.groupby("camera_id")["group"].first()
    curves = shape.groupby("group").mean().stack().reset_index()
    curves.columns = ["group", "hour", "relative"]
    sizes = shape["group"].value_counts()
    curves["group"] = curves["group"].map(lambda g: f"{g} ({sizes[g]} cameras)")
    colors = {f"{g} ({sizes[g]} cameras)": c for g, c in theme.GROUP_COLORS.items() if g in sizes}

    figure = px.line(curves, x="hour", y="relative", color="group", markers=True,
                     color_discrete_map=colors,
                     labels={"hour": "Hour of day", "relative": "Relative to camera average"})
    figure.add_hline(y=1, line_color=theme.BORDER)
    figure.update_xaxes(dtick=1)
    return theme.style_chart(figure)


def light_chart(counted):
    """Grouped bars: raw YOLO count and adjusted count per light level."""
    means = counted.groupby("light")[["vehicles", "vehicles_adjusted"]].mean()
    means = means.reindex([level for level in ["day", "dusk", "night"] if level in means.index])
    long = means.reset_index().melt(id_vars="light", var_name="measure", value_name="value")
    long["measure"] = long["measure"].map({"vehicles": "raw YOLO count", "vehicles_adjusted": "adjusted count"})
    figure = px.bar(long, x="light", y="value", color="measure", barmode="group", text_auto=".2f",
                    color_discrete_map={"raw YOLO count": theme.NEUTRAL, "adjusted count": theme.ACCENT},
                    labels={"light": "", "value": theme.VEHICLES_LABEL})
    return theme.style_chart(figure)
