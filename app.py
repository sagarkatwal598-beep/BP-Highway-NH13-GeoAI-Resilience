import os
import streamlit as st
import geopandas as gpd
import pandas as pd
import numpy as np
import requests
import folium
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE CONFIG & CUSTOM CSS (WHITE / NAVY BLUE / ORANGE)
# ---------------------------------------------------------
st.set_page_config(
    page_title="DoR Nepal | BP Highway (NH13) GeoAI Resilience System",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* Global background & typography */
    .stApp {
        background-color: #F4F7FB;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }

    /* Executive Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0B2D4E 0%, #164E87 65%, #1E6091 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #FFFFFF;
        border-bottom: 5px solid #EA580C;
        box-shadow: 0 8px 24px rgba(15, 61, 104, 0.16);
        margin-bottom: 1.25rem;
    }
    .hero-badge {
        display: inline-block;
        background-color: rgba(234, 88, 12, 0.92);
        color: #FFFFFF;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        margin: 0.15rem 0 0.35rem 0;
        letter-spacing: -0.01em;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #DCE8F5;
        margin: 0;
    }

    /* Custom KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        border-left: 5px solid #0F3D68;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.75rem;
    }
    .kpi-card.orange {
        border-left-color: #EA580C;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #64748B;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-delta {
        font-size: 0.8rem;
        font-weight: 600;
        color: #0F3D68;
        margin-top: 0.25rem;
    }
    .kpi-card.orange .kpi-delta {
        color: #EA580C;
    }

    /* Section Card Wrapper */
    .section-header {
        font-size: 1.12rem;
        font-weight: 700;
        color: #0F3D68;
        border-left: 4px solid #EA580C;
        padding-left: 0.65rem;
        margin: 0.5rem 0 0.9rem 0;
    }

    /* Map Legend Strip */
    .legend-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 1rem;
        background: #FFFFFF;
        padding: 0.65rem 1rem;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        margin-bottom: 0.75rem;
        font-size: 0.83rem;
        font-weight: 600;
        color: #334155;
    }
    .legend-dot {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 3px;
        margin-right: 6px;
        vertical-align: middle;
    }

    /* Clean Multiselect Pills (Navy Blue instead of harsh red) */
    span[data-baseweb="tag"] {
        background-color: #E0ECFF !important;
        color: #0F3D68 !important;
        border: 1px solid #93C5FD !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
    }
    span[data-baseweb="tag"] svg {
        fill: #0F3D68 !important;
    }

    /* Styled Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #E8EEF5;
        padding: 6px;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #0F3D68 !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. DATA LOADING & LIVE OPEN-METEO RAINFALL API
# ---------------------------------------------------------
@st.cache_data
def load_corridor_data():
    gdf = gpd.read_file("bp_highway_phase3_final.gpkg").to_crs(epsg=4326)
    if "length_m" not in gdf.columns:
        gdf["length_m"] = 100.0
    gdf["chainage_km"] = np.arange(len(gdf)) * 0.1
    return gdf

gdf = load_corridor_data()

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

# ---------------------------------------------------------
# 3. SIDEBAR CONTROLS
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🇳🇵 DoR Asset Intelligence")
    st.caption("National Highway 13 (`NH13`) • Decision-Support Console")
    st.divider()

    mode = st.radio(
        "**Operational Mode**",
        [
            "Long-Term Infrastructure Priority (Annual Budget)",
            "Live Monsoon Early Warning (Open-Meteo API)",
        ],
    )

    simulate_cloudburst = False
    if mode == "Live Monsoon Early Warning (Open-Meteo API)":
        simulate_cloudburst = st.toggle(
            "🌧️ Simulate Monsoon Cloudburst (+135 mm / 72h)",
            value=True,
            help="Stress-tests corridor vulnerability under an Ashoj-scale storm event.",
        )

    st.divider()
    selected_sectors = st.multiselect(
        "**Filter DoR Maintenance Sectors**",
        options=list(gdf["dor_sector"].unique()),
        default=list(gdf["dor_sector"].unique()),
    )

    min_score_filter = st.slider(
        "**Highlight Stations Above Risk Score**",
        min_value=0,
        max_value=90,
        value=0,
        step=5,
    )

    st.divider()
    st.info(
        "**Methodology:** 150m geotechnical buffer × XGBoost (AUC 0.998) × NetworkX multi-hub detour model × WorldPop 100m."
    )

if not selected_sectors:
    st.warning("Please select at least one DoR Maintenance Sector in the sidebar.")
    st.stop()

df_view = gdf[gdf["dor_sector"].isin(selected_sectors)].copy()

# Compute active score
if mode == "Long-Term Infrastructure Priority (Annual Budget)":
    df_view["active_score"] = df_view["risk_index"]
    score_label = "Composite Risk Index"
    mode_badge = "ANNUAL CAPITAL BUDGETING MODE"
else:
    rain_input = df_view["live_72h_rain_mm"] + (135.0 if simulate_cloudburst else 0.0)
    df_view["effective_rain_mm"] = rain_input
    rain_factor = np.clip(rain_input / 120.0, 0.25, 1.50)
    df_view["active_score"] = np.clip(df_view["risk_index"] * rain_factor, 0, 100).round(2)
    score_label = "Live Monsoon Alert Score"
    mode_badge = (
        "LIVE MONSOON EARLY WARNING • CLOUDBURST STRESS TEST"
        if simulate_cloudburst
        else "LIVE MONSOON EARLY WARNING • REAL-TIME TELEMETRY"
    )

df_view = df_view[df_view["active_score"] >= min_score_filter].copy()

def classify_tier(score):
    if score >= 70:
        return "Tier 1: Critical Protection (≥70)"
    elif score >= 50:
        return "Tier 2: Slope / Gabion Work (50–69)"
    elif score >= 35:
        return "Tier 3: Drainage & Bio-Eng (35–49)"
    return "Tier 4: Routine Maintenance (<35)"

df_view["display_tier"] = df_view["active_score"].apply(classify_tier)

# ---------------------------------------------------------
# 4. HERO HEADER BANNER & KPI CARDS
# ---------------------------------------------------------
st.markdown(f"""
<div class="hero-banner">
    <div class="hero-badge">{mode_badge}</div>
    <div class="hero-title">🛣️ GeoAI Highway Corridor Resilience & Multi-Hazard Risk System</div>
    <p class="hero-sub">
        <strong>BP Highway (NH13):</strong> Dhulikhel – Nepalthok – Khurkot – Sindhulimadhi – Bardibas &nbsp;|&nbsp;
        157.61 km &nbsp;|&nbsp; 100m DoR Chainage Resolution (EPSG:32645)
    </p>
</div>
""", unsafe_allow_html=True)

critical_stations = df_view[df_view["active_score"] >= 70]
total_km = len(df_view) * 0.1
crit_km = len(critical_stations) * 0.1
max_detour = df_view["detour_penalty_hr"].max() if len(df_view) else 0.0
pop_served = int(df_view.drop_duplicates("dor_sector")["catchment_pop"].sum()) if len(df_view) else 0

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Active Corridor Length</div>
        <div class="kpi-value">{total_km:.1f} km</div>
        <div class="kpi-delta">📍 {len(df_view):,} stations monitored</div>
    </div>""", unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="kpi-card orange">
        <div class="kpi-label">Critical Intervention Zone</div>
        <div class="kpi-value">{crit_km:.1f} km</div>
        <div class="kpi-delta">⚠️ {len(critical_stations)} Tier-1 stations (Score ≥ 70)</div>
    </div>""", unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Max Strategic Detour Delay</div>
        <div class="kpi-value">+{max_detour:.2f} hrs</div>
        <div class="kpi-delta">🚛 Eastern Terai & Ramechhap lifelines</div>
    </div>""", unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="kpi-card orange">
        <div class="kpi-label">5 km Service Catchment</div>
        <div class="kpi-value">{pop_served:,}</div>
        <div class="kpi-delta">👥 WorldPop 100m demographic exposure</div>
    </div>""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 5. FOUR STRUCTURED WORKSPACE TABS
# ---------------------------------------------------------
tab_map, tab_analytics, tab_shap, tab_register = st.tabs([
    "🗺️ Corridor Map & Chainage Profile",
    "📊 Sector & Budget Analytics",
    "🧠 GeoAI Explainability (SHAP) & Inspector",
    "📋 DoR Priority Action Register",
])

# === TAB 1: INTERACTIVE MAP + LONGITUDINAL PROFILE ===
with tab_map:
    st.markdown('<div class="section-header">Spatial Chainage Risk Distribution (100m Resolution)</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="legend-bar">
        <span><i class="legend-dot" style="background:#DC2626;"></i>Tier 1: Immediate Capital Protection (≥70)</span>
        <span><i class="legend-dot" style="background:#EA580C;"></i>Tier 2: Slope Retaining / Gabion (50–69)</span>
        <span><i class="legend-dot" style="background:#FACC15;"></i>Tier 3: Drainage & Bio-Engineering (35–49)</span>
        <span><i class="legend-dot" style="background:#16A34A;"></i>Tier 4: Routine Maintenance (&lt;35)</span>
    </div>
    """, unsafe_allow_html=True)

    def get_color(score):
        if score >= 70:
            return "#DC2626"
        elif score >= 50:
            return "#EA580C"
        elif score >= 35:
            return "#FACC15"
        return "#16A34A"

    m = folium.Map(location=[27.36, 85.82], zoom_start=10, tiles="CartoDB positron")
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Esri Satellite Terrain",
        overlay=False,
        control=True,
    ).add_to(m)

    folium.GeoJson(
        df_view,
        name="BP Highway 100m Risk Segments",
        style_function=lambda feat: {
            "color": get_color(feat["properties"]["active_score"]),
            "weight": 6,
            "opacity": 0.92,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=[
                "station",
                "dor_sector",
                "elev_m",
                "slope_deg",
                "height_above_river_m",
                "detour_penalty_hr",
                "active_score",
            ],
            aliases=[
                "DoR Station:",
                "Sector:",
                "Elevation (m):",
                "Slope Angle (°):",
                "Height Above River (m):",
                "Detour Penalty (hr):",
                f"{score_label}:",
            ],
        ),
    ).add_to(m)

    folium.LayerControl().add_to(m)
    st_folium(m, use_container_width=True, height=480, returned_objects=[])

    # Longitudinal Chainage Risk Strip Chart
    st.markdown('<div class="section-header">Longitudinal Risk & Terrain Profile Along NH13 (Dhulikhel → Bardibas)</div>', unsafe_allow_html=True)
    fig_profile = go.Figure()
    fig_profile.add_trace(
        go.Scatter(
            x=df_view["chainage_km"],
            y=df_view["active_score"],
            mode="lines",
            name=score_label,
            line=dict(color="#0F3D68", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(15, 61, 104, 0.12)",
            customdata=np.stack((df_view["station"], df_view["dor_sector"], df_view["slope_deg"], df_view["height_above_river_m"]), axis=-1),
            hovertemplate=(
                "<b>Station %{customdata[0]}</b> (%{x:.1f} km)<br>"
                "Sector: %{customdata[1]}<br>"
                f"{score_label}: <b>%{{y:.1f}}</b><br>"
                "Slope: %{customdata[2]:.1f}° | River Clearance: %{customdata[3]:.1f} m<extra></extra>"
            ),
        )
    )
    fig_profile.add_hline(
        y=70,
        line_dash="dash",
        line_color="#EA580C",
        annotation_text="Tier-1 Critical Intervention Threshold (70)",
        annotation_position="top right",
    )
    fig_profile.update_layout(
        height=310,
        margin=dict(l=20, r=20, t=25, b=20),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        xaxis_title="Distance from Dhulikhel Zero-Point (km)",
        yaxis_title=score_label,
        yaxis=dict(range=[0, 105]),
    )
    st.plotly_chart(fig_profile, use_container_width=True)

# === TAB 2: SECTOR & BUDGET ANALYTICS ===
with tab_analytics:
    c_left, c_right = st.columns(2)

    with c_left:
        st.markdown('<div class="section-header">Corridor Length by DoR Maintenance Tier (km)</div>', unsafe_allow_html=True)
        tier_summary = (
            df_view.groupby("display_tier", as_index=False)
            .size()
            .rename(columns={"size": "stations"})
        )
        tier_summary["length_km"] = tier_summary["stations"] * 0.1
        color_map = {
            "Tier 1: Critical Protection (≥70)": "#DC2626",
            "Tier 2: Slope / Gabion Work (50–69)": "#EA580C",
            "Tier 3: Drainage & Bio-Eng (35–49)": "#FACC15",
            "Tier 4: Routine Maintenance (<35)": "#16A34A",
        }
        fig_donut = px.pie(
            tier_summary,
            names="display_tier",
            values="length_km",
            hole=0.52,
            color="display_tier",
            color_discrete_map=color_map,
        )
        fig_donut.update_traces(textposition="inside", textinfo="value+percent")
        fig_donut.update_layout(
            height=370,
            margin=dict(l=15, r=15, t=20, b=20),
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=-0.3),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with c_right:
        st.markdown('<div class="section-header">Mean & Peak Risk Score Across DoR Sectors</div>', unsafe_allow_html=True)
        sec_summary = (
            df_view.groupby("dor_sector", as_index=False)
            .agg(
                mean_score=("active_score", "mean"),
                max_score=("active_score", "max"),
                critical_km=("active_score", lambda s: (s >= 70).sum() * 0.1),
            )
        )
        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                x=sec_summary["dor_sector"],
                y=sec_summary["mean_score"].round(1),
                name="Mean Risk Score",
                marker_color="#0F3D68",
            )
        )
        fig_bar.add_trace(
            go.Bar(
                x=sec_summary["dor_sector"],
                y=sec_summary["max_score"].round(1),
                name="Peak Station Score",
                marker_color="#EA580C",
            )
        )
        fig_bar.update_layout(
            barmode="group",
            height=370,
            margin=dict(l=15, r=15, t=20, b=20),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FAFC",
            yaxis_title="Score (0–100)",
            xaxis_tickangle=-18,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# === TAB 3: SHAP EXPLAINABILITY & SINGLE-STATION INSPECTOR ===
with tab_shap:
    col_img, col_insp = st.columns([1.15, 1])

    with col_img:
        st.markdown('<div class="section-header">XGBoost Multi-Hazard Feature Attribution (SHAP Audit)</div>', unsafe_allow_html=True)
        if os.path.exists("bp_highway_shap_summary.png"):
            st.image(
                "bp_highway_shap_summary.png",
                caption="Global SHAP Summary: Physical drivers of cut-slope & river toe-scour failure along NH13.",
                use_container_width=True,
            )
        else:
            st.info("Upload `bp_highway_shap_summary.png` to the repository root to display the SHAP summary plot here.")

    with col_insp:
        st.markdown('<div class="section-header">Single-Station Geotechnical & Network Inspector</div>', unsafe_allow_html=True)
        station_list = df_view.sort_values("active_score", ascending=False)["station"].tolist()
        chosen_station = st.selectbox("Select DoR Chainage Station (Sorted Highest Risk First):", station_list)
        row = df_view[df_view["station"] == chosen_station].iloc[0]

        st.markdown(f"""
        <div class="kpi-card orange">
            <div class="kpi-label">{row['dor_sector']}</div>
            <div class="kpi-value">Station {row['station']} &nbsp;|&nbsp; Score: {row['active_score']:.1f} / 100</div>
            <div class="kpi-delta">{row['display_tier']}</div>
        </div>
        """, unsafe_allow_html=True)

        m1, m2 = st.columns(2)
        m1.metric("Elevation (SRTM 30m)", f"{row['elev_m']:.1f} m")
        m2.metric("Cut-Slope Angle", f"{row['slope_deg']:.2f}°")

        m3, m4 = st.columns(2)
        m3.metric("Height Above River (HAND)", f"{row['height_above_river_m']:.2f} m")
        m4.metric("XGBoost Hazard Prob.", f"{row['hazard_prob']*100:.1f}%")

        m5, m6 = st.columns(2)
        m5.metric("Strategic Detour Delay", f"+{row['detour_penalty_hr']:.2f} hrs")
        m6.metric("Live 72h Rainfall", f"{row['live_72h_rain_mm']:.1f} mm")

# === TAB 4: PRIORITY ACTION REGISTER ===
with tab_register:
    st.markdown('<div class="section-header">Department of Roads (DoR) Priority Maintenance Register</div>', unsafe_allow_html=True)
    top_n = st.slider("Number of Top Critical Stations to Display:", 10, 200, 25, step=5)

    display_cols = [
        "station",
        "dor_sector",
        "display_tier",
        "elev_m",
        "slope_deg",
        "height_above_river_m",
        "hazard_prob",
        "detour_penalty_hr",
        "catchment_pop",
        "active_score",
    ]
    top_table = (
        df_view.sort_values(by="active_score", ascending=False)
        .head(top_n)[display_cols]
        .rename(
            columns={
                "station": "Chainage",
                "dor_sector": "DoR Sector",
                "display_tier": "Priority Tier",
                "elev_m": "Elev (m)",
                "slope_deg": "Slope (°)",
                "height_above_river_m": "River Clearance (m)",
                "hazard_prob": "Hazard Prob",
                "detour_penalty_hr": "Detour Delay (hr)",
                "catchment_pop": "5km Pop",
                "active_score": score_label,
            }
        )
    )

    st.dataframe(top_table, use_container_width=True, height=430)

    csv_bytes = top_table.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Official DoR Priority Action Register (CSV)",
        data=csv_bytes,
        file_name="DoR_BP_Highway_Priority_Register.csv",
        mime="text/csv",
    )
