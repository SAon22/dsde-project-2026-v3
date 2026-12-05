"""Page 4: External Factors. Rain, nearby places and PM2.5 next to the traffic counts."""

import plotly.express as px
import streamlit as st
from plotly.subplots import make_subplots

import data
import theme

PLACE_NAMES = {"schools_500m": "Schools", "malls_markets_500m": "Malls / markets",
               "hospitals_500m": "Hospitals", "transit_500m": "Rail / BTS / MRT stations",
               "bus_stops_500m": "Bus stops"}


def render(rows):
    theme.page_header("External Factors", "Scraped data: rain (Open-Meteo), places (OpenStreetMap), PM2.5")
    counted = data.counted_only(rows)
    if counted.empty:
        st.warning("No data matches the current filters.")
        return

    rain_section(counted)
    st.divider()
    places_section(counted)
    st.divider()
    pm25_section(counted)

    theme.method_notes([
        f"**Rain** (Open-Meteo, one value for the whole city): dry = 0 mm in that hour · light rain = under "
        f"{data.HEAVY_RAIN_MM:g} mm · heavy rain = {data.HEAVY_RAIN_MM:g} mm or more.",
        "**Raw averages** mix different cameras and times of day, so they can mislead. The **controlled** "
        "comparison takes heavy rain minus dry inside each camera-hour (same camera, same hour), then averages. "
        "It shows an association, not a proven cause.",
        "Rain can also make images harder for YOLO, so part of a drop may be detection, not fewer vehicles.",
        "**Nearby places:** counted from OpenStreetMap within 500 m of each camera. Spearman correlation runs "
        "from −1 to +1 (0 = no link). Correlation is not cause, and cameras see different road lengths.",
        "**PM2.5:** modelled estimate from the Open-Meteo Air Quality API for one city-wide point "
        "(Air4Thai station history was not available for these dates). Context only, not used for conclusions.",
    ])


# ---------- rain ----------

def rain_section(counted):
    st.subheader("Rain")

    left, right = st.columns(2, gap="large")
    with left:
        theme.section("Raw averages (not controlled)", "Vehicles per frame by weather")
        st.plotly_chart(raw_rain_chart(counted), width="stretch")
    with right:
        theme.section("Controlled comparison: same camera, same hour", "Heavy rain minus dry")
        differences, summary = data.controlled_rain_comparison(counted)
        if summary is None:
            st.info("Not enough heavy-rain and dry data in the current filters.")
        else:
            cards = st.columns(3)
            cards[0].metric("Veh/frame change", f"{summary['difference']:+.2f}", border=True)
            cards[1].metric("Relative change", f"{summary['percent']:+.0f}%", border=True)
            cards[2].metric("Share lower", f"{summary['share_lower']:.0f}%", border=True,
                            help="Share of camera-hours where heavy rain had fewer vehicles than dry.")
            st.plotly_chart(difference_histogram(differences), width="stretch")
            st.caption(f"Based on {summary['pairs']} camera-hours with both heavy-rain and dry data.")

    theme.section("Rain and traffic over the week", "City-wide hourly rain (top) and average vehicles per frame (bottom).")
    st.plotly_chart(timeline_chart(counted), width="stretch")


def raw_rain_chart(counted):
    means = (counted.groupby("weather")["vehicles_adjusted"].mean()
             .reindex(["dry", "light rain", "heavy rain"]).dropna().reset_index())
    figure = px.bar(means, x="weather", y="vehicles_adjusted", text_auto=".2f",
                    color_discrete_sequence=["#94A3B8"],
                    labels={"weather": "", "vehicles_adjusted": theme.VEHICLES_LABEL})
    return theme.style_chart(figure, height=260)


def difference_histogram(differences):
    figure = px.histogram(differences, nbins=30, color_discrete_sequence=[theme.ACCENT],
                          labels={"value": "Heavy rain − dry (veh/frame)", "count": "Camera-hours"})
    figure.add_vline(x=0, line_color=theme.TEXT)
    figure.update_layout(showlegend=False, yaxis_title="Camera-hours")
    return theme.style_chart(figure, height=200)


def timeline_chart(counted):
    hour = counted["slot"].dt.floor("h")
    hourly = counted.groupby(hour).agg(rain_mm=("rain_mm", "first"), vehicles=("vehicles_adjusted", "mean"))
    hourly = hourly.asfreq("h")  # adds the night hours as empty, so lines break instead of jumping
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.35, 0.65])
    figure.add_bar(x=hourly.index, y=hourly["rain_mm"], marker_color=theme.ACCENT, name="Rain (mm)", row=1, col=1)
    figure.add_scatter(x=hourly.index, y=hourly["vehicles"], mode="lines", line=dict(color=theme.TEXT, width=1.5),
                       name=theme.VEHICLES_LABEL, row=2, col=1)
    figure.update_yaxes(title_text="mm", row=1, col=1)
    figure.update_yaxes(title_text="Veh/frame", row=2, col=1)
    figure.update_layout(showlegend=False)
    return theme.style_chart(figure, height=340)


# ---------- places ----------

def places_section(counted):
    st.subheader("Nearby places")
    columns = list(PLACE_NAMES) + ["vehicles_adjusted", "congestion"]
    by_camera = counted.groupby(["camera_id", "location_en"], dropna=False)[columns].mean().reset_index()

    left, right = st.columns([1.3, 2], gap="large")
    with left:
        theme.section("Spearman correlation", "−1 to +1, 0 = no link")
        correlation = by_camera[list(PLACE_NAMES) + ["vehicles_adjusted", "congestion"]].corr(method="spearman")
        table = correlation.loc[list(PLACE_NAMES), ["vehicles_adjusted", "congestion"]].round(2)
        table.index = [PLACE_NAMES[name] for name in table.index]
        table.columns = ["Veh/frame", "Occupancy"]
        st.dataframe(table.style.format("{:.2f}"), width="stretch")  # always 2 decimals
        st.caption(f"n = {len(by_camera)} cameras")
    with right:
        place = st.selectbox("Place type", list(PLACE_NAMES), format_func=PLACE_NAMES.get)
        figure = px.scatter(by_camera, x=place, y="vehicles_adjusted", hover_name="location_en",
                            color_discrete_sequence=[theme.ACCENT],
                            labels={place: f"{PLACE_NAMES[place]} within 500 m", "vehicles_adjusted": theme.VEHICLES_LABEL})
        st.plotly_chart(theme.style_chart(figure, height=300), width="stretch")


# ---------- PM2.5 ----------

def pm25_section(counted):
    st.subheader("PM2.5")
    st.caption("Modelled city-wide estimate, shown for context only.")
    hourly = counted.groupby(counted["slot"].dt.floor("h"))["pm25"].first().asfreq("h").reset_index()
    figure = px.line(hourly, x="slot", y="pm25", color_discrete_sequence=["#94A3B8"],
                     labels={"slot": "", "pm25": "PM2.5 (µg/m³)"})
    st.plotly_chart(theme.style_chart(figure, height=220), width="stretch")
