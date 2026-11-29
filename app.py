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
# 1. PAGE CONFIG & MINIMALIST EDITORIAL CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="BP Highway (NH13) | Corridor Resilience Explorer",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp {
        background-color: #FAFAFA;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Clean Airy Header */
    .clean-header {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 14px;
        padding: 1.35rem 1.75rem;
        margin-bottom: 1.2rem;
    }
    .status-pill {
        display: inline-block;
        background-color: #CCFBF1;
        color: #0F766E;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }
    .status-pill.alert {
        background-color: #FEF3C7;
        color: #B45309;
    }
    .header-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #111827;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.015em;
    }
    .header-sub {
        font-size: 0.9rem;
        color: #6B7280;
        margin: 0;
    }

    /* Subtle Hairline KPI Cards */
    .metric-box {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.6rem;
    }
    .metric-title {
        font-size: 0.78rem;
        font-weight: 600;
        color: #6B7280;
        margin-bottom: 0.25rem;
    }
    .metric-num {
        font-size: 1.55rem;
        font-weight: 700;
        color: #111827;
        line-height: 1.2;
    }
    .metric-note {
        font-size: 0.78rem;
        color: #0F766E;
        margin-top: 0.25rem;
        font-weight: 500;
    }

    /* Minimal Legend Strip */
    .soft-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 1.2rem;
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 0.55rem 1rem;
        margin-bottom: 0.75rem;
        font-size: 0.82rem;
        color: #374151;
    }
    .dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 6px;
    }

    /* Soft Neutral Sidebar Tags */
    span[data-baseweb="tag"] {
        background-color: #F3F4F6 !important;
        color: #1F2937 !important;
        border: 1px solid #D1D5DB !important;
        border-radius: 6px !important;
        font-weight: 500 !important;
    }
    span[data-baseweb="tag"] svg {
        fill: #4B5563 !important;
    }

    /* Clean Underline Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.5rem;
        border-bottom: 1px solid #E5E7EB;
        background: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.6rem 0.2rem;
        font-weight: 600;
        color: #6B7280;
        background: transparent !important;
    }
    .stTabs [aria-selected="true"] {
        color: #0F766E !important;
        border-bottom: 2px solid #0F766E !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. DATA & LIVE RAINFALL LOADER
# ---------------------------------------------------------
@st.cache_data
def load_corridor_data():
    gdf = gpd.read_file("bp_highway_phase3_final.gpkg").to_crs(epsg=4326)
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
    records = []
    for sec, (lat, lon) in sector_coords.items():
        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&hourly=rain&past_days=1&forecast_days=2&timezone=Asia%2FKathmandu"
        )
        try:
            resp = requests.get(url, timeout=10).json()
            rain_72h = round(float(np.nansum(resp.get("hourly", {}).get("rain", [0.0]))), 1)
        except Exception:
            rain_72h = 0.0
        records.append({"dor_sector": sec, "live_72h_rain_mm": rain_72h})
    return pd.DataFrame(records)

gdf = gdf.merge(fetch_live_monsoon_rain(), on="dor_sector", how="left")

# ---------------------------------------------------------
# 3. SIDEBAR CONTROLS
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛣️ NH13 Controls")
    st.caption("BP Highway • Dept. of Roads (Nepal)")
    st.divider()

    mode = st.radio(
        "Assessment Mode",
        [
            "Annual Maintenance Priority",
            "Live Monsoon Early Warning",
        ],
    )

    simulate_cloudburst = False
    if mode == "Live Monsoon Early Warning":
        simulate_cloudburst = st.toggle(
            "Simulate Cloudburst (+135 mm / 72h)",
            value=True,
            help="Preview corridor alert status during an extreme monsoon event.",
        )

    st.divider()
    selected_sectors = st.multiselect(
        "Corridor Sectors",
        options=list(gdf["dor_sector"].unique()),
        default=list(gdf["dor_sector"].unique()),
    )

    st.divider()
    st.caption(
        "Built with 100m DoR chainage slicing, GEE satellite terrain, XGBoost + SHAP, NetworkX detours & WorldPop."
    )

if not selected_sectors:
    st.info("Select at least one corridor sector in the sidebar to view data.")
    st.stop()

df_view = gdf[gdf["dor_sector"].isin(selected_sectors)].copy()

if mode == "Annual Maintenance Priority":
    df_view["active_score"] = df_view["risk_index"]
    score_label = "Resilience Risk Score"
    pill_text = "Annual Capital Planning Mode"
    pill_class = "status-pill"
else:
    rain_input = df_view["live_72h_rain_mm"] + (135.0 if simulate_cloudburst else 0.0)
    rain_factor = np.clip(rain_input / 120.0, 0.25, 1.50)
    df_view["active_score"] = np.clip(df_view["risk_index"] * rain_factor, 0, 100).round(2)
    score_label = "Monsoon Alert Score"
    pill_text = "Monsoon Cloudburst Simulation Active" if simulate_cloudburst else "Live Open-Meteo Telemetry"
    pill_class = "status-pill alert"

def get_tier_name(s):
    if s >= 70:
        return "Tier 1: Immediate Protection"
    elif s >= 50:
        return "Tier 2: Slope / Gabion"
    elif s >= 35:
        return "Tier 3: Drainage & Bio-Eng"
    return "Tier 4: Routine Maintenance"

df_view["tier_label"] = df_view["active_score"].apply(get_tier_name)

# ---------------------------------------------------------
# 4. CLEAN HEADER & 4 METRIC CARDS
# ---------------------------------------------------------
st.markdown(f"""
<div class="clean-header">
    <span class="{pill_class}">{pill_text}</span>
    <div class="header-title">BP Highway (NH13) Corridor Resilience Explorer</div>
    <p class="header-sub">Dhulikhel – Nepalthok – Khurkot – Sindhulimadhi – Bardibas &nbsp;•&nbsp; 157.6 km across 1,577 stations (100m resolution)</p>
</div>
""", unsafe_allow_html=True)

crit_df = df_view[df_view["active_score"] >= 70]
k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">Monitored Alignment</div>
        <div class="metric-num">{len(df_view)*0.1:.1f} km</div>
        <div class="metric-note">{len(df_view):,} chainage stations</div>
    </div>""", unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">Priority Intervention Zone</div>
        <div class="metric-num">{len(crit_df)*0.1:.1f} km</div>
        <div class="metric-note">{len(crit_df)} stations with score ≥ 70</div>
    </div>""", unsafe_allow_html=True)

with k3:
    max_det = df_view["detour_penalty_hr"].max() if len(df_view) else 0.0
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">Max Regional Detour</div>
        <div class="metric-num">+{max_det:.2f} hrs</div>
        <div class="metric-note">Terai & Ramechhap lifelines</div>
    </div>""", unsafe_allow_html=True)

with k4:
    pop_val = int(df_view.drop_duplicates("dor_sector")["catchment_pop"].sum())
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">5 km Catchment Population</div>
        <div class="metric-num">{pop_val:,}</div>
        <div class="metric-note">WorldPop 100m estimate</div>
    </div>""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 5. THREE CLEAN TABS
# ---------------------------------------------------------
tab_explore, tab_insights, tab_data = st.tabs([
    "🗺️ Interactive Corridor Map",
    "📊 Insights & Model Explainability",
    "📋 DoR Priority Register",
])

# === TAB 1: INTERACTIVE MAP WITH LANDMARK FLY-TO ===
with tab_explore:
    col_jump, col_leg = st.columns([1.1, 2.2])
    with col_jump:
        landmarks = {
            "Full BP Highway Overview (157.6 km)": ([27.36, 85.82], 10),
            "Sector S2: Roshi Khola Gorge (Bhakundebesi–Nepalthok)": ([27.49, 85.73], 12),
            "Sector S3: Sunkoshi Hotspot (Stations 65+600 to 70+600)": ([27.41, 85.88], 13),
            "Sector S4: Mahabharat Ridge & Sindhuli Gadhi": ([27.27, 85.94], 12),
            "Sector S5: Chure Foothills & Bardibas Junction": ([27.06, 85.89], 12),
        }
        chosen_view = st.selectbox("Quick-Jump to Corridor Landmark:", list(landmarks.keys()))
        map_center, map_zoom = landmarks[chosen_view]

    with col_leg:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        st.markdown("""
        <div class="soft-legend">
            <span><i class="dot" style="background:#E11D48;"></i>Critical (≥70)</span>
            <span><i class="dot" style="background:#F59E0B;"></i>High (50–69)</span>
            <span><i class="dot" style="background:#38BDF8;"></i>Moderate (35–49)</span>
            <span><i class="dot" style="background:#10B981;"></i>Low / Routine (&lt;35)</span>
        </div>
        """, unsafe_allow_html=True)

    def soft_color(score):
        if score >= 70:
            return "#E11D48"   # Rose Red
        elif score >= 50:
            return "#F59E0B"   # Warm Amber
        elif score >= 35:
            return "#38BDF8"   # Sky Blue
        return "#10B981"       # Emerald Green

    m = folium.Map(location=map_center, zoom_start=map_zoom, tiles="CartoDB positron")
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Satellite Imagery",
        overlay=False,
        control=True,
    ).add_to(m)

    folium.GeoJson(
        df_view,
        name="NH13 Risk Alignment",
        style_function=lambda feat: {
            "color": soft_color(feat["properties"]["active_score"]),
            "weight": 5,
            "opacity": 0.9,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["station", "dor_sector", "slope_deg", "height_above_river_m", "active_score"],
            aliases=["Station:", "Sector:", "Slope (°):", "Height Above River (m):", f"{score_label}:"],
        ),
    ).add_to(m)

    folium.LayerControl().add_to(m)
    st_folium(m, use_container_width=True, height=460, returned_objects=[])

    # Clean Longitudinal Profile Chart
    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=df_view["chainage_km"],
            y=df_view["active_score"],
            mode="lines",
            line=dict(color="#0F766E", width=1.6),
            fill="tozeroy",
            fillcolor="rgba(15, 118, 110, 0.08)",
            customdata=np.stack((df_view["station"], df_view["dor_sector"]), axis=-1),
            hovertemplate="<b>Station %{customdata[0]}</b> (%{x:.1f} km)<br>%{customdata[1]}<br>Score: <b>%{y:.1f}</b><extra></extra>",
        )
    )
    fig_line.add_hline(y=70, line_dash="dot", line_color="#E11D48", annotation_text="Critical Threshold (70)")
    fig_line.update_layout(
        title=dict(text="Longitudinal Risk Profile (0+000 Dhulikhel → 157+600 Bardibas)", font=dict(size=14, color="#1F2937")),
        height=270,
        margin=dict(l=15, r=15, t=40, b=15),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAFAFA",
        xaxis_title="Distance from Dhulikhel (km)",
        yaxis_title=score_label,
        yaxis=dict(range=[0, 105], gridcolor="#F3F4F6"),
        xaxis=dict(gridcolor="#F3F4F6"),
    )
    st.plotly_chart(fig_line, use_container_width=True)

# === TAB 2: CHARTS, SHAP & STATION INSPECTOR ===
with tab_insights:
    c1, c2 = st.columns(2)
    with c1:
        tier_df = df_view.groupby("tier_label", as_index=False).size()
        tier_df["km"] = tier_df["size"] * 0.1
        fig_pie = px.pie(
            tier_df,
            names="tier_label",
            values="km",
            hole=0.58,
            title="Maintenance Tier Share (km)",
            color="tier_label",
            color_discrete_map={
                "Tier 1: Immediate Protection": "#E11D48",
                "Tier 2: Slope / Gabion": "#F59E0B",
                "Tier 3: Drainage & Bio-Eng": "#38BDF8",
                "Tier 4: Routine Maintenance": "#10B981",
            },
        )
        fig_pie.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        sec_df = df_view.groupby("dor_sector", as_index=False).agg(avg_score=("active_score", "mean"))
        fig_sec = px.bar(
            sec_df,
            x="avg_score",
            y="dor_sector",
            orientation="h",
            title="Average Risk Score by DoR Sector",
            color_discrete_sequence=["#0F766E"],
        )
        fig_sec.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=40, b=10),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FAFAFA",
            xaxis_title="Mean Score (0–100)",
            yaxis_title="",
        )
        st.plotly_chart(fig_sec, use_container_width=True)

    st.divider()
    col_shap, col_card = st.columns([1.15, 1])
    with col_shap:
        st.markdown("#### Model Feature Importance (SHAP Audit)")
        if os.path.exists("bp_highway_shap_summary.png"):
            st.image("bp_highway_shap_summary.png", use_container_width=True)
        else:
            st.caption("Upload `bp_highway_shap_summary.png` to display the SHAP summary chart.")

    with col_card:
        st.markdown("#### Inspect Individual 100m Station")
        stations_sorted = df_view.sort_values("active_score", ascending=False)["station"].tolist()
        sel_st = st.selectbox("Choose Chainage Station:", stations_sorted)
        r = df_view[df_view["station"] == sel_st].iloc[0]

        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-title">{r['dor_sector']}</div>
            <div class="metric-num">Station {r['station']} • {r['active_score']:.1f}/100</div>
            <div class="metric-note">{r['tier_label']}</div>
        </div>
        """, unsafe_allow_html=True)

        a, b = st.columns(2)
        a.metric("Cut-Slope Angle", f"{r['slope_deg']:.1f}°")
        b.metric("Height Above River", f"{r['height_above_river_m']:.1f} m")
        c, d = st.columns(2)
        c.metric("Elevation", f"{r['elev_m']:.0f} m")
        d.metric("Detour Delay", f"+{r['detour_penalty_hr']:.2f} hrs")

# === TAB 3: PRIORITY REGISTER ===
with tab_data:
    st.markdown("#### DoR Maintenance Priority Register")
    n_rows = st.slider("Rows to display:", 10, 150, 25, step=5)
    cols = ["station", "dor_sector", "tier_label", "slope_deg", "height_above_river_m", "detour_penalty_hr", "active_score"]
    reg_df = (
        df_view.sort_values("active_score", ascending=False)
        .head(n_rows)[cols]
        .rename(columns={
            "station": "Station",
            "dor_sector": "Sector",
            "tier_label": "Maintenance Tier",
            "slope_deg": "Slope (°)",
            "height_above_river_m": "River Clearance (m)",
            "detour_penalty_hr": "Detour (hr)",
            "active_score": score_label,
        })
    )
    st.dataframe(reg_df, use_container_width=True, height=400)
    st.download_button(
        "Download Priority Table (CSV)",
        data=reg_df.to_csv(index=False).encode("utf-8"),
        file_name="BP_Highway_Priority_Register.csv",
        mime="text/csv",
    )
