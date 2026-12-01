 
# BP Highway (NH13) GeoAI Corridor Resilience & Capital Optimization Engine
https://bp-highway-nh13-geoai-resilience-mpsumqdpsvcje5xsmew5tx.streamlit.app/

An end-to-end Geospatial AI, network criticality, and operations-research decision-support platform built for **Nepal's National Highway 13 (BP Highway: Dhulikhel – Nepalthok – Khurkot – Sindhulimadhi – Bardibas)**. 

Designed around **Department of Roads (DoR)** engineering workflows, the system evaluates compound monsoon landslide and river toe-scour hazards across **157.61 km (1,577 continuous 100m chainage stations)**, simulates real-time cloudburst alerts, prescribes physics-driven structural countermeasures, and solves a **0–1 Mixed-Integer Linear Program (MILP)** to maximize risk reduction under constrained annual capital budgets.

---

## Core Capabilities

* **100m DoR Chainage Segmentation:** Slices the entire NH13 arterial alignment (`0+000` at Dhulikhel to `157+600` at Bardibas) in `EPSG:32645` across five operational DoR sectors (`S1` through `S5`).
* **Multi-Hazard GeoAI Susceptibility Model:** Trained an `XGBoost` classifier (`ROC-AUC: 0.998`) on satellite terrain, hydrological, and vegetation predictors, audited with **SHAP (SHapley Additive exPlanations)** to isolate physical failure drivers along the Roshi Khola and Sunkoshi gorges.
* **Strategic Network Detour & Population Exposure:** Models regional corridor severances via `NetworkX` multi-hub routing (quantifying a `+3.03 hr` weighted detour penalty when upper sectors `S1–S3` are severed) integrated with `WorldPop` 100m catchment demographics (`200,452` corridor residents within 5 km).
* **Live Monsoon Telemetry & Cloudburst Simulator:** Streams 72-hour precipitation forecasts per sector from the **Open-Meteo API** (`Asia/Kathmandu`) with an interactive `+135 mm / 72h` cloudburst stress-test calibrated against Ashoj 2081 (September 2024) failure thresholds.
* **Physics-Driven DoR Countermeasure & Cost Estimator:** Maps each 100m station's dominant failure mode (`height_above_river_m` vs. `slope_deg`) to targeted civil structures—such as *Plum Concrete Toe Walls with Flexible Gabion Launching Aprons* or *Anchored Gabion Retaining Walls with Sub-Surface Drains*—and estimates preliminary costs in **NPR Lakhs per 100m**.
* **HiGHS MILP Capital Allocation Solver:** Uses `scipy.optimize.milp` to select the exact portfolio of 100m stations that maximizes detour-weighted corridor resilience within any user-defined annual DoR budget ceiling (in NPR Millions / Crore).

---

## Four-Phase Technical Architecture

1. **Phase 1 — Alignment Extraction & Chainage Indexing:** Extracted NH13 centerline geometry via `OSMnx`, projected to `UTM Zone 45N (EPSG:32645)`, and generated 1,577 contiguous 100m linear reference segments.
2. **Phase 2 — Cloud Earth Observation Pipeline (`Google Earth Engine`):** Sampled **NASA SRTM 30m DEM** (elevation, cut-slope angle, aspect), **MERIT Hydro** (Height Above Nearest Drainage / river clearance), **Sentinel-2** (pre-monsoon NDVI), and **CHIRPS** historical monsoon rainfall intensity across every station.
3. **Phase 3 — Risk Scoring, Network Graph & Geospatial Packaging:** Combined hazard probability, `NetworkX` detour penalties, and `WorldPop` exposure into a normalized `0–100` Composite Risk Index, exporting the scored corridor to `bp_highway_phase3_final.gpkg`.
4. **Phase 4 — Interactive Streamlit Decision-Support App:** Built a clean, lightweight web dashboard (`app.py`) featuring interactive `Folium` vector/satellite mapping, landmark quick-jump navigation, live weather telemetry, real-time MILP budget optimization, and downloadable Engineering Bill of Quantities (BoQ) CSV registers.

---

## Repository Structure

```text
BP-Highway-NH13-GeoAI-Resilience/
├── .streamlit/
│   └── config.toml                  # Custom off-white & muted teal UI theme
├── app.py                           # Main Streamlit dashboard & SciPy HiGHS MILP solver
├── bp_highway_phase3_final.gpkg     # Scored 1,577-station GeoPackage (EPSG:4326 / 32645)
├── bp_highway_shap_summary.png      # Global SHAP feature importance audit plot
├── requirements.txt                 # Python dependencies for Streamlit Community Cloud
└── README.md                        # Project documentation
