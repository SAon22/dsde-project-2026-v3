"""Shared styles and settings for the dashboard."""

import streamlit as st

# Colors
TEXT = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"
ACCENT = "#2563EB"
NEUTRAL = "#94A3B8"

# Low to high traffic intensity
TRAFFIC_SCALE = [
    "#FEF3C7", "#FCD34D", "#F59E0B",
    "#EA580C", "#DC2626", "#7F1D1D"
]

GROUP_COLORS = {
    "evening peak": "#EA580C",
    "morning peak": "#2563EB",
    "stable": "#0D9488"
}

GROUP_TEXT_COLORS = {
    "evening peak": "orange",
    "morning peak": "blue",
    "stable": "green"
}

DAY_TYPE_COLORS = {"weekday": TEXT, "weekend": ACCENT}

# Dataset and metric labels
DATA_PERIOD = "25–31 Aug 2026"

VEHICLES_LABEL = "Vehicles / frame"
VEHICLES_HELP = (
    "Average adjusted vehicle count in one 10-minute snapshot: "
    "the vehicles YOLO counted inside the camera's road area (ROI), "
    "multiplied by the correction factor for the light level "
    "(day, dusk or night)."
)

OCCUPANCY_LABEL = "Road occupancy"
OCCUPANCY_HELP = (
    "Share of the road area (ROI) covered by vehicle bounding boxes. "
    "A rough proxy: boxes are larger than vehicles, and it does not "
    "measure speed or congestion directly."
)

CHART_HEIGHT = 320
MAP_HEIGHT = 520

# OpenStreetMap settings
BASEMAP_TILES = ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"]
BASEMAP_CREDIT = "© OpenStreetMap contributors"
BASEMAP_OPACITY = 0.55

# Sidebar logo
WORDMARK = f"""
<svg xmlns="http://www.w3.org/2000/svg" width="168" height="32" viewBox="0 0 168 32">
    <rect x="0" y="6" width="20" height="20" rx="3" fill="{TEXT}"/>
    <rect x="5" y="11" width="10" height="3" fill="#F59E0B"/>
    <rect x="5" y="18" width="6" height="3" fill="#FFFFFF"/>
    <text x="28" y="22" font-family="Helvetica, Arial, sans-serif"
          font-size="17" font-weight="700" fill="{TEXT}">BKK Traffic</text>
</svg>""".strip()


def apply_page_style():
    st.markdown(
        f"""
        <style>
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2rem;
        }}

        h1 {{
            font-size: 1.75rem !important;
            font-weight: 700;
        }}

        h4 {{
            font-weight: 600;
            margin-bottom: 0.2rem;
        }}

        /* KPI metrics */
        .st-key-kpi [data-testid="stColumn"] + [data-testid="stColumn"] {{
            border-left: 1px solid {BORDER};
            padding-left: 18px;
        }}

        .st-key-kpi [data-testid="stMetricValue"] {{
            font-variant-numeric: tabular-nums;
        }}

        /* Camera details */
        .bkk-facts {{
            width: 100%;
            font-size: 0.9rem;
            margin-bottom: 10px;
            border: none;
        }}

        .bkk-facts td {{
            border: none !important;
            padding: 3px 12px 3px 0 !important;
            vertical-align: top;
        }}

        .bkk-facts td:first-child {{
            color: {MUTED};
            white-space: nowrap;
        }}

        /* Method notes */
        .st-key-notes p, .st-key-notes li {{
            font-size: 0.85rem;
            color: {MUTED};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title, subtitle):
    st.title(title)
    st.caption(
        f"{subtitle}  ·  :material/history: "
        f"Historical dataset, {DATA_PERIOD}. Not real-time."
    )


def adjustment_note(counted):
    # Read correction factors from the dataset
    factors = counted.groupby("light")["correction_factor"].first()

    factor_text = ", ".join(
        f"{light} ×{factors[light]:.2f}"
        for light in ["day", "dusk", "night"]
        if light in factors.index
    )

    return (
        "**Adjusted vehicle count:** YOLO's raw count multiplied by one "
        f"correction factor per light level ({factor_text}). "
        "The factors come from the pilot hand count "
        "(hand count ÷ YOLO count), so daytime counts are adjusted too, "
        "not only night ones."
    )


def section(title, caption=None):
    st.markdown(f"#### {title}")

    if caption:
        st.caption(caption)


def method_notes(notes):
    st.divider()

    with st.container(key="notes"):
        st.markdown("**Method notes**\n" + "\n".join(f"- {note}" for note in notes))


def style_chart(figure, height=CHART_HEIGHT):
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        font=dict(size=13, color=TEXT),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            title_text=""
        ),
        hoverlabel=dict(bgcolor="white", font_size=13),
    )

    figure.update_xaxes(
        showgrid=False,
        linecolor=BORDER,
        title_font=dict(color=MUTED)
    )

    figure.update_yaxes(
        gridcolor=BORDER,
        zeroline=False,
        title_font=dict(color=MUTED)
    )

    return figure


def style_map(figure, center, zoom, height):
    # Draw map tiles below the camera markers
    figure.update_layout(
        map=dict(
            style="white-bg",
            center=center,
            zoom=zoom,
            layers=[
                dict(
                    below="traces",
                    sourcetype="raster",
                    source=BASEMAP_TILES,
                    sourceattribution=BASEMAP_CREDIT,
                    opacity=BASEMAP_OPACITY
                )
            ],
        ),
        height=height,
        margin=dict(l=0, r=0, t=0, b=0),
    )

    return figure