"""Main entry point for the BKK Traffic dashboard."""

import streamlit as st

import data
import theme
from views import explorer, external, overview, patterns

st.set_page_config(
    page_title="BKK Traffic",
    page_icon=":material/traffic:",
    layout="wide"
)

theme.apply_page_style()
st.logo(theme.WORDMARK, size="large")

table = data.load_table()

# Sidebar filters
with st.sidebar:
    all_dates = sorted(table["date"].unique())

    dates = st.select_slider(
        "Dates", 
        options=all_dates, 
        value=(all_dates[0], all_dates[-1]),
        format_func=lambda d: d.strftime("%a %d")
    )

    day_type = st.segmented_control(
        "Day type", 
        ["All", "Weekday", "Weekend"], 
        default="All"
    ) or "All"

    hours = st.slider("Hours", 6, 21, (6, 21), format="%d:00")

    groups = st.pills(
        "Daily pattern", 
        data.GROUPS, 
        selection_mode="multi", 
        default=data.GROUPS,
        format_func=lambda group: f":{theme.GROUP_TEXT_COLORS[group]}[{group}]"
    )

    # Show all groups if none are selected
    groups = groups or data.GROUPS

    st.caption(
        f"Historical data · {theme.DATA_PERIOD} · not real-time  \n"
        "Sources: BMA CCTV · YOLO11m · Open-Meteo · OpenStreetMap"
    )

rows = data.apply_filters(table, dates, day_type, hours, groups)


# Dashboard pages
def overview_page():
    overview.render(rows)


def patterns_page():
    patterns.render(rows)


def explorer_page():
    explorer.render(rows)


def external_page():
    external.render(rows)


# Page navigation
page = st.navigation([
    st.Page(
        overview_page,
        title="Overview",
        icon=":material/dashboard:",
        default=True
    ),
    st.Page(
        patterns_page,
        title="Traffic Patterns",
        icon=":material/show_chart:",
        url_path="patterns"
    ),
    st.Page(
        explorer_page,
        title="Camera Explorer",
        icon=":material/videocam:",
        url_path="explorer"
    ),
    st.Page(
        external_page,
        title="External Factors",
        icon=":material/rainy:",
        url_path="external"
    ),
])

page.run()