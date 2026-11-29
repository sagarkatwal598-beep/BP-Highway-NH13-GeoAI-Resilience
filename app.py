
import streamlit as st
import geopandas as gpd
import pandas as pd
import numpy as np
import requests
import folium
from streamlit_folium import st_folium

# 1. Page Configuration (Department of Roads Executive Styling)
st.set_page_config(
    page_title="DoR Nepal | BP Highway (NH13) GeoAI Resilience System",
    page_icon="🛣️",
    layout="wide"
)

st.title("🛣️ GeoAI Highway Corridor Resilience & Multi-Hazard Risk System")
st.markdown("**Corridor:** BP Highway (NH13: Dhulikhel – Nepalthok – Khurkot – Sindhuli – Bardibas | 157.6 km | 100m Chainage Resolution)")

# 2. Load Master Phase 3 Scored Corridor Dataset
@st.cache_data
def load_corridor_data():
    gdf = gpd.read_file("bp_highway_phase3_final.gpkg").to_crs(epsg=4326)
    return gdf

gdf = load_corridor_data()

# 3. Fetch Live Rainfall & 48-Hr Forecast from Open-Meteo API for Each DoR Sector
@st.cache_data(ttl=1800)
def fetch_live_monsoon_rain():
    sector_coords = {
        "S1: Dhulikhel - Bhakundebesi": (27.59, 85.59),
        "S2: Bhakundebesi - Nepalthok (Roshi Gorge)": (27.50, 85.72),
        "S3: Nepalthok - Khurkot (Sunkoshi Corridor)": (27.39, 85.90),
        "S4: Khurkot - Sindhulimadhi (Mahabharat Pass)": (27.27, 85.95),
        "S5: Sindhulimadhi - Bardibas (Chure-Terai)": (27.10, 85.90),
    }
    rain_records = []
    for sec, (lat, lon) in sector_coords.items():
        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&hourly=rain&past_days=1&forecast_days=2&timezone=Asia%2FKathmandu"
        )
        try:
            resp = requests.get(url, timeout=10).json()
            hourly_rain = resp.get("hourly", {}).get("rain", [0.0])
            rain_72h = round(float(np.nansum(hourly_rain)), 1)
        except Exception:
            rain_72h = 0.0
        rain_records.append({"dor_sector": sec, "live_72h_rain_mm": rain_72h})
    return pd.DataFrame(rain_records)

df_live_rain = fetch_live_monsoon_rain()
gdf = gdf.merge(df_live_rain, on="dor_sector", how="left")

# 4. Sidebar Controls: Operational Mode Toggle & Sector Filter
st.sidebar.header("⚙️ DoR Decision-Support Controls")
mode = st.sidebar.radio(
    "Select Operational Mode:",
    ["Long-Term Infrastructure Priority (Annual Budget)", "Live Monsoon Early Warning (Open-Meteo API)"]
)

simulate_cloudburst = False
if mode == "Live Monsoon Early Warning (Open-Meteo API)":
    simulate_cloudburst = st.sidebar.checkbox(
        "🌧️ Simulate Extreme Monsoon Cloudburst (+135 mm / 72h)",
        value=False,
        help="Test how the highway responds during a severe monsoon storm even during dry months."
    )

selected_sectors = st.sidebar.multiselect(
    "Filter by DoR Maintenance Sector:",
    options=gdf["dor_sector"].unique(),
    default=list(gdf["dor_sector"].unique())
)

df_view = gdf[gdf["dor_sector"].isin(selected_sectors)].copy()

# 5. Compute Active Score Based on Selected Mode
if mode == "Long-Term Infrastructure Priority (Annual Budget)":
    df_view["active_score"] = df_view["risk_index"]
    score_label = "Composite Resilience Risk Index (0-100)"
else:
    rain_input = df_view["live_72h_rain_mm"] + (135.0 if simulate_cloudburst else 0.0)
    df_view["effective_rain_mm"] = rain_input
    # Dynamic Live Monsoon Risk amplifies physical hazard when 72h rainfall approaches critical threshold (120mm)
    rain_factor = np.clip(rain_input / 120.0, 0.25, 1.50)
    df_view["active_score"] = np.clip(df_view["risk_index"] * rain_factor, 0, 100).round(2)
    score_label = "Live Monsoon Alert Score (0-100)"

# 6. Top Executive KPI Strip
c1, c2, c3, c4 = st.columns(4)
critical_stations = df_view[df_view["active_score"] >= 70]
c1.metric("Monitored Corridor", f"{df_view['length_m'].sum()/1000:.1f} km", f"{len(df_view)} stations")
c2.metric("Critical Intervention Length", f"{len(critical_stations)*0.1:.1f} km", f"{len(critical_stations)} stations (>=70)")
c3.metric("Max Network Detour Penalty", f"+{df_view['detour_penalty_hr'].max():.2f} hrs", "Ramechhap / Terai reroute")
c4.metric("5km Service Catchment Pop.", f"{df_view.drop_duplicates('dor_sector')['catchment_pop'].sum():,}", "WorldPop 100m")

# 7. Interactive Folium Map
st.subheader(f"🗺️ Interactive Chainage Risk Map — {mode}")

m = folium.Map(location=[27.36, 85.82], zoom_start=10, tiles="OpenStreetMap")
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri", name="Satellite Terrain", overlay=False, control=True
).add_to(m)

def get_color(score):
    if score >= 70:
        return "#d7191c"   # Red: Immediate Critical Protection
    elif score >= 50:
        return "#fdae61"   # Orange: High Priority Slope/River Work
    elif score >= 35:
        return "#ffffbf"   # Yellow: Moderate Drainage/Bio-Eng
    else:
        return "#1a9641"   # Green: Routine Maintenance

folium.GeoJson(
    df_view,
    name="BP Highway 100m Risk Segments",
    style_function=lambda feat: {
        "color": get_color(feat["properties"]["active_score"]),
        "weight": 6,
        "opacity": 0.92
    },
    tooltip=folium.GeoJsonTooltip(
        fields=["station", "dor_sector", "slope_deg", "height_above_river_m", "detour_penalty_hr", "active_score"],
        aliases=["Chainage:", "Sector:", "Slope (deg):", "Height Above River (m):", "Detour Delay (hr):", f"{score_label}:"]
    )
).add_to(m)

folium.LayerControl().add_to(m)
st_folium(m, width=1300, height=520, returned_objects=[])

# 8. DoR Priority Maintenance Register & CSV Export
st.subheader("📋 DoR Maintenance Priority Action Register (Top 25 Critical Chainages)")
top_table = (
    df_view.sort_values(by="active_score", ascending=False)
    .head(25)[["station", "dor_sector", "elev_m", "slope_deg", "height_above_river_m",
               "hazard_prob", "detour_penalty_hr", "catchment_pop", "active_score"]]
)
st.dataframe(top_table, use_container_width=True)

csv_bytes = top_table.to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️ Download Official DoR Priority Action Table (CSV)",
    data=csv_bytes,
    file_name="DoR_BP_Highway_Priority_Register.csv",
    mime="text/csv"
)
