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
from scipy.optimize import milp, LinearConstraint, Bounds

# ---------------------------------------------------------
# 1. PAGE CONFIG & MINIMALIST EDITORIAL CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="BP Highway (NH13) | Capital Optimization & Resilience",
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
        font-size: 1.5rem;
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
# 2. DATA, LIVE RAINFALL & PHYSICS-DRIVEN COST ESTIMATOR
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

def prescribe_engineering_treatment(row):
    """
    Assigns a physics-based DoR structural countermeasure and indicative cost
    (NPR Lakhs per 100m chainage) based on river clearance, slope angle, and risk score.
    """
    score = row["active_score"]
    hand = row["height_above_river_m"]
    slope = row["slope_deg"]

    if score >= 70:
        if hand < 8.5 and slope >= 30.0:
            return (
                "Compound: Plum Concrete Toe Wall + Anchored Gabion Retaining Wall",
                68.0,  # NPR 68 Lakhs / 100m
                0.85,  # 85% risk reduction effectiveness
            )
        elif hand < 8.5:
            return (
                "River Scour: Plum Concrete Toe Wall + Flexible Gabion Launching Apron",
                46.0,  # NPR 46 Lakhs / 100m
                0.82,
            )
        else:
            return (
                "Slope Failure: Tiered Gabion Wall + Horizontal Sub-Drains + Shotcrete",
                42.0,  # NPR 42 Lakhs / 100m
                0.80,
            )
    elif score >= 50:
        if hand < 10.0:
            return (
                "River Edge: Heavy Gabion Crate Revetment & Riprap Protection",
                26.0,  # NPR 26 Lakhs / 100m
                0.70,
            )
        return (
            "Cut-Slope: Breast Wall + Bench Terracing & Bio-Engineering",
            22.0,  # NPR 22 Lakhs / 100m
            0.68,
        )
    elif score >= 35:
        return (
            "Drainage: Lined Trapezoidal Side-Drains + Cascade Chutes + Vetiver",
            8.5,   # NPR 8.5 Lakhs / 100m
            0.50,
        )
    else:
        return (
            "Routine: Seasonal Drain Clearing & Surface Patching",
            1.8,   # NPR 1.8 Lakhs / 100m
            0.20,
        )

 @st.cache_data
def solve_dor_budget_milp(df_opt_records, budget_npr_millions):
    """
    0-1 Integer Linear Program (SciPy HiGHS MILP) selecting the optimal subset of 100m stations
    that maximizes weighted risk reduction within the annual DoR capital budget.
    """
    df_sub = pd.DataFrame(df_opt_records)
    n = len(df_sub)
    if n == 0:
        return []

    budget_lakhs = float(budget_npr_millions) * 10.0
    detour_weight = 1.0 + (df_sub["detour_penalty_hr"].to_numpy() / 3.0)
    benefit = df_sub["active_score"].to_numpy() * df_sub["efficiency"].to_numpy() * detour_weight
    costs = df_sub["est_cost_lakhs"].to_numpy()

    # Minimize negative benefit subject to sum(cost_i * x_i) <= budget_lakhs, x_i in {0, 1}
    res = milp(
        c=-benefit,
        integrality=np.ones(n),
        bounds=Bounds(lb=np.zeros(n), ub=np.ones(n)),
        constraints=LinearConstraint(A=costs.reshape(1, -1), lb=-np.inf, ub=budget_lakhs),
    )

    if res.success and res.x is not None:
        return [int(round(val)) for val in res.x]

    # Fallback greedy ranking if solver hits numerical edge case
    order = np.argsort(-(benefit / np.maximum(costs, 1e-6)))
    flags = [0] * n
    spent = 0.0
    for idx in order:
        if spent + costs[idx] <= budget_lakhs:
            flags[idx] = 1
            spent += costs[idx]
    return flags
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
    st.markdown("**💰 DoR Annual Capital Budget**")
    annual_budget_m = st.slider(
        "Available Capital Budget (NPR Millions)",
        min_value=100,
        max_value=2500,
        value=650,
        step=50,
        help="100 Million NPR = 10 Crore NPR. PuLP selects the highest-impact stations within this cap.",
    )
    st.caption(f"Equals **NPR {annual_budget_m / 10:.1f} Crore** ({annual_budget_m * 10:,} Lakhs)")

    st.divider()
    selected_sectors = st.multiselect(
        "Corridor Sectors",
        options=list(gdf["dor_sector"].unique()),
        default=list(gdf["dor_sector"].unique()),
    )

if not selected_sectors:
    st.info("Select at least one corridor sector in the sidebar to view data.")
    st.stop()

df_view = gdf[gdf["dor_sector"].isin(selected_sectors)].copy().reset_index(drop=True)

if mode == "Annual Maintenance Priority":
    df_view["active_score"] = df_view["risk_index"]
    score_label = "Resilience Risk Score"
    pill_text = "Annual Capital Planning & PuLP Optimization Mode"
    pill_class = "status-pill"
else:
    rain_input = df_view["live_72h_rain_mm"] + (135.0 if simulate_cloudburst else 0.0)
    rain_factor = np.clip(rain_input / 120.0, 0.25, 1.50)
    df_view["active_score"] = np.clip(df_view["risk_index"] * rain_factor, 0, 100).round(2)
    score_label = "Monsoon Alert Score"
    pill_text = "Monsoon Cloudburst Simulation Active" if simulate_cloudburst else "Live Open-Meteo Telemetry"
    pill_class = "status-pill alert"

# Apply physics-based countermeasure & cost estimator
treatments = df_view.apply(prescribe_engineering_treatment, axis=1)
df_view["countermeasure"] = [t[0] for t in treatments]
df_view["est_cost_lakhs"] = [t[1] for t in treatments]
df_view["efficiency"] = [t[2] for t in treatments]

# Solve PuLP MILP Budget Optimization (focusing on non-routine stations score >= 35)
opt_candidates = df_view[df_view["active_score"] >= 35].copy().reset_index()
if len(opt_candidates) > 0:
    opt_records = opt_candidates[["active_score", "est_cost_lakhs", "efficiency", "detour_penalty_hr"]].to_dict("records")
    funded_flags = solve_dor_budget_milp(opt_records, annual_budget_m)
    opt_candidates["is_funded"] = funded_flags
    funded_indices = set(opt_candidates[opt_candidates["is_funded"] == 1]["index"])
    df_view["budget_status"] = [
        "Funded (Optimal FY Plan)" if idx in funded_indices else ("Deferred (Budget Cap)" if df_view.loc[idx, "active_score"] >= 35 else "Routine Upkeep")
        for idx in df_view.index
    ]
else:
    df_view["budget_status"] = "Routine Upkeep"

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
    <div class="header-title">BP Highway (NH13) Corridor Resilience & Capital Optimizer</div>
    <p class="header-sub">Dhulikhel – Nepalthok – Khurkot – Sindhulimadhi – Bardibas &nbsp;•&nbsp; 157.6 km across 1,577 stations (100m DoR chainage)</p>
</div>
""", unsafe_allow_html=True)

crit_df = df_view[df_view["active_score"] >= 70]
funded_df = df_view[df_view["budget_status"] == "Funded (Optimal FY Plan)"]
total_need_cr = df_view[df_view["active_score"] >= 35]["est_cost_lakhs"].sum() / 100.0
funded_spend_cr = funded_df["est_cost_lakhs"].sum() / 100.0

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">Critical Intervention Need</div>
        <div class="metric-num">{len(crit_df)*0.1:.1f} km</div>
        <div class="metric-note">{len(crit_df)} Tier-1 stations (Score ≥ 70)</div>
    </div>""", unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">Total Corridor Capital Need</div>
        <div class="metric-num">NPR {total_need_cr:.1f} Cr</div>
        <div class="metric-note">All Tier 1–3 structural works</div>
    </div>""", unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">PuLP Optimal Funded Length</div>
        <div class="metric-num">{len(funded_df)*0.1:.1f} km</div>
        <div class="metric-note">{len(funded_df)} stations funded (NPR {funded_spend_cr:.2f} Cr)</div>
    </div>""", unsafe_allow_html=True)

with k4:
    pop_val = int(df_view.drop_duplicates("dor_sector")["catchment_pop"].sum())
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-title">5 km Catchment & Max Detour</div>
        <div class="metric-num">{pop_val:,}</div>
        <div class="metric-note">+{df_view['detour_penalty_hr'].max():.2f} hrs max regional detour</div>
    </div>""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 5. FOUR CLEAN TABS
# ---------------------------------------------------------
tab_explore, tab_optimizer, tab_insights, tab_data = st.tabs([
    "🗺️ Interactive Corridor Map",
    "💰 PuLP Budget Optimizer & Costing",
    "📊 Insights & Model Explainability",
    "📋 DoR Engineering BoQ Register",
])

# === TAB 1: INTERACTIVE MAP WITH LANDMARK FLY-TO ===
with tab_explore:
    col_jump, col_layer, col_leg = st.columns([1.2, 1.0, 1.8])
    with col_jump:
        landmarks = {
            "Full BP Highway Overview (157.6 km)": ([27.36, 85.82], 10),
            "Sector S2: Roshi Khola Gorge (Bhakundebesi–Nepalthok)": ([27.49, 85.73], 12),
            "Sector S3: Sunkoshi Hotspot (Stations 65+600 to 70+600)": ([27.41, 85.88], 13),
            "Sector S4: Mahabharat Ridge & Sindhuli Gadhi": ([27.27, 85.94], 12),
            "Sector S5: Chure Foothills & Bardibas Junction": ([27.06, 85.89], 12),
        }
        chosen_view = st.selectbox("Quick-Jump to Landmark:", list(landmarks.keys()))
        map_center, map_zoom = landmarks[chosen_view]

    with col_layer:
        map_color_mode = st.selectbox(
            "Color Map By:",
            ["Hazard Risk Tier", "PuLP Budget Allocation Plan"],
        )

    with col_leg:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if map_color_mode == "Hazard Risk Tier":
            st.markdown("""
            <div class="soft-legend">
                <span><i class="dot" style="background:#E11D48;"></i>Critical (≥70)</span>
                <span><i class="dot" style="background:#F59E0B;"></i>High (50–69)</span>
                <span><i class="dot" style="background:#38BDF8;"></i>Moderate (35–49)</span>
                <span><i class="dot" style="background:#10B981;"></i>Routine (&lt;35)</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="soft-legend">
                <span><i class="dot" style="background:#0F766E;"></i>Funded in Optimal Plan</span>
                <span><i class="dot" style="background:#F59E0B;"></i>Deferred (Budget Limit)</span>
                <span><i class="dot" style="background:#D1D5DB;"></i>Routine Upkeep</span>
            </div>
            """, unsafe_allow_html=True)

    def segment_color(props):
        if map_color_mode == "Hazard Risk Tier":
            s = props["active_score"]
            if s >= 70:
                return "#E11D48"
            elif s >= 50:
                return "#F59E0B"
            elif s >= 35:
                return "#38BDF8"
            return "#10B981"
        else:
            st_val = props["budget_status"]
            if st_val == "Funded (Optimal FY Plan)":
                return "#0F766E"
            elif st_val == "Deferred (Budget Cap)":
                return "#F59E0B"
            return "#D1D5DB"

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
        name="NH13 Alignment",
        style_function=lambda feat: {
            "color": segment_color(feat["properties"]),
            "weight": 5,
            "opacity": 0.92,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["station", "dor_sector", "active_score", "countermeasure", "est_cost_lakhs", "budget_status"],
            aliases=["Station:", "Sector:", f"{score_label}:", "Prescribed Design:", "Est. Cost (NPR Lakhs):", "Budget Plan:"],
        ),
    ).add_to(m)

    folium.LayerControl().add_to(m)
    st_folium(m, use_container_width=True, height=450, returned_objects=[])

# === TAB 2: PULP BUDGET OPTIMIZER & COUNTERMEASURE BREAKDOWN ===
with tab_optimizer:
    st.markdown("#### Optimal Capital Allocation Summary (PuLP MILP Solver)")
    st.caption(
        f"Under an annual budget ceiling of **NPR {annual_budget_m:,} Million ({annual_budget_m/10:.1f} Crore)**, "
        f"the solver funds **{len(funded_df)} stations ({len(funded_df)*0.1:.1f} km)** totaling **NPR {funded_spend_cr:.2f} Crore**."
    )

    col_opt1, col_opt2 = st.columns(2)

    with col_opt1:
        sec_budget = (
            df_view[df_view["active_score"] >= 35]
            .groupby(["dor_sector", "budget_status"], as_index=False)
            .agg(cost_crore=("est_cost_lakhs", lambda x: round(x.sum() / 100.0, 2)))
        )
        fig_b = px.bar(
            sec_budget,
            x="dor_sector",
            y="cost_crore",
            color="budget_status",
            barmode="stack",
            title="Funded vs. Deferred Capital Need by Sector (NPR Crore)",
            color_discrete_map={
                "Funded (Optimal FY Plan)": "#0F766E",
                "Deferred (Budget Cap)": "#F59E0B",
            },
        )
        fig_b.update_layout(
            height=370,
            margin=dict(l=10, r=10, t=40, b=10),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FAFAFA",
            xaxis_title="",
            yaxis_title="NPR Crore",
            xaxis_tickangle=-15,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_b, use_container_width=True)

    with col_opt2:
        cm_summary = (
            funded_df.groupby("countermeasure", as_index=False)
            .agg(
                stations=("station", "count"),
                total_crore=("est_cost_lakhs", lambda x: round(x.sum() / 100.0, 2)),
            )
            .sort_values("total_crore", ascending=True)
        )
        if len(cm_summary) > 0:
            fig_cm = px.bar(
                cm_summary,
                x="total_crore",
                y="countermeasure",
                orientation="h",
                title="Funded Investment by Engineering Countermeasure (NPR Crore)",
                color_discrete_sequence=["#0F766E"],
            )
            fig_cm.update_layout(
                height=370,
                margin=dict(l=10, r=10, t=40, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FAFAFA",
                xaxis_title="Allocated Budget (NPR Crore)",
                yaxis_title="",
            )
            st.plotly_chart(fig_cm, use_container_width=True)
        else:
            st.info("Increase the annual capital budget slider in the sidebar to fund structural countermeasures.")

# === TAB 3: INSIGHTS & SHAP EXPLAINABILITY ===
with tab_insights:
    col_shap, col_card = st.columns([1.15, 1])
    with col_shap:
        st.markdown("#### Model Feature Importance (SHAP Audit)")
        if os.path.exists("bp_highway_shap_summary.png"):
            st.image("bp_highway_shap_summary.png", use_container_width=True)
        else:
            st.caption("Upload `bp_highway_shap_summary.png` to display the SHAP summary chart.")

    with col_card:
        st.markdown("#### Inspect Individual 100m Station & Design")
        stations_sorted = df_view.sort_values("active_score", ascending=False)["station"].tolist()
        sel_st = st.selectbox("Choose Chainage Station:", stations_sorted)
        r = df_view[df_view["station"] == sel_st].iloc[0]

        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-title">{r['dor_sector']} • {r['budget_status']}</div>
            <div class="metric-num">Station {r['station']} • {r['active_score']:.1f}/100</div>
            <div class="metric-note">{r['countermeasure']}</div>
        </div>
        """, unsafe_allow_html=True)

        a, b = st.columns(2)
        a.metric("Cut-Slope Angle", f"{r['slope_deg']:.1f}°")
        b.metric("Height Above River", f"{r['height_above_river_m']:.1f} m")
        c, d = st.columns(2)
        c.metric("Est. Structural Cost", f"NPR {r['est_cost_lakhs']:.1f} Lakhs")
        d.metric("Detour Delay", f"+{r['detour_penalty_hr']:.2f} hrs")

# === TAB 4: ENGINEERING BOQ & PRIORITY REGISTER ===
with tab_data:
    st.markdown("#### DoR Preliminary Engineering Estimate & Priority Register")
    filter_choice = st.radio(
        "Filter Register:",
        ["All Critical & High-Risk Stations", "Only PuLP-Funded Stations (FY Optimal Plan)"],
        horizontal=True,
    )

    reg_source = funded_df if filter_choice == "Only PuLP-Funded Stations (FY Optimal Plan)" else df_view
    n_rows = st.slider("Rows to display:", 10, 350, 30, step=10)

    cols = [
        "station",
        "dor_sector",
        "budget_status",
        "countermeasure",
        "est_cost_lakhs",
        "slope_deg",
        "height_above_river_m",
        "detour_penalty_hr",
        "active_score",
    ]
    reg_df = (
        reg_source.sort_values(by="active_score", ascending=False)
        .head(n_rows)[cols]
        .rename(columns={
            "station": "Station",
            "dor_sector": "Sector",
            "budget_status": "Budget Status",
            "countermeasure": "Prescribed Countermeasure",
            "est_cost_lakhs": "Est. Cost (NPR Lakhs)",
            "slope_deg": "Slope (°)",
            "height_above_river_m": "River Clearance (m)",
            "detour_penalty_hr": "Detour (hr)",
            "active_score": score_label,
        })
    )
    st.dataframe(reg_df, use_container_width=True, height=400)
    st.download_button(
        "Download Engineering Estimate & Priority Register (CSV)",
        data=reg_df.to_csv(index=False).encode("utf-8"),
        file_name="BP_Highway_DoR_Optimal_BoQ_Register.csv",
        mime="text/csv",
    )
