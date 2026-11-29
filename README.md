# Virtual Solar Irradiance Sensor & PV Analytics

**Live App:** [solar-irradiance-nrel-ibl.streamlit.app](https://solar-irradiance-nrel-ibl.streamlit.app)

A Python data analytics and machine learning pipeline that calibrates low-cost Wireless Sensor Network (WSN) telemetry into solar Global Horizontal Irradiance (GHI, W/m²) and rooftop photovoltaic (PV) power estimates using a Random Forest model.

*Course:* EC105203EC (Data Analytics Project) — R.No.: 12, 14, 15, 98

---

## Datasets & Attribution

Raw datasets are excluded from this repository due to file size limits (`data/raw/` is listed in `.gitignore`). All processed artifacts required to run the dashboard are included in `data/processed/`, `models/`, and `outputs/`.

1. **Intel Berkeley Research Lab Sensor Data (2004)**
   - **Source:** Samuel Madden, MIT CSAIL — [Intel Lab Data](http://db.csail.mit.edu/labdata/labdata.html)
   - **Description:** ~2.31 million time-stamped telemetry packets (temperature, humidity, light, battery voltage) collected from 54 Mica2Dot wireless sensor motes between February 28 and April 5, 2004.
   - **Usage:** Cleaned for low-voltage ADC saturation faults and aggregated into 30-minute windows.

2. **NREL National Solar Radiation Database (NSRDB)**
   - **Source:** National Renewable Energy Laboratory (NREL) — [NSRDB Data Viewer](https://nsrdb.nrel.gov/)
   - **Description:** 30-minute ground-truth solar irradiance records (GHI, DNI, DHI) for Berkeley, CA (2004), temporally aligned with the WSN window.

---

## License & Usage Terms

- **Source Code (`src/`):** Licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
- **Datasets:** The MIT License applies strictly to the code and analysis scripts in this repository. The underlying Intel Berkeley WSN and NREL NSRDB datasets remain subject to their respective original academic and public-domain terms.

<p align="center">
  ────────── ❦ ──────────
</p>

## Project Motivation: Why a Virtual Solar Sensor?

Measuring solar Global Horizontal Irradiance (GHI, $\text{W/m}^2$) accurately on the ground normally requires a research-grade **pyranometer** (a glass-domed thermopile sensor). By contrast, indoor Wireless Sensor Network (WSN) motes use inexpensive photodiodes that measure illuminance in **Lux** ($\text{lm/m}^2$).

While natural sunlight follows an approximate luminous efficacy of:

$$1\text{ W/m}^2 \approx 100\text{–}120\text{ Lux}$$

a fixed linear multiplier breaks down in practice for two reasons:
1. **Spectral mismatch:** Lux weights light by human eye sensitivity (visible photopic curve), whereas GHI captures total electromagnetic energy across UV, visible, and near-infrared wavelengths.
2. **Indoor interference:** The Intel Berkeley motes sit indoors, mixing diffused window daylight with overhead fluorescent office lighting ($\sim 400\text{ Lux}$) and thermal lag.

A **virtual solar sensor** bridges this gap by training a machine learning model to learn the non-linear calibration mapping from low-cost indoor WSN telemetry (`light`, `temperature`, `humidity`) and cyclical time of day to outdoor NREL ground-truth `GHI`.

```mermaid
flowchart LR
    NREL["NREL NSRDB<br/>30-min Solar Truth"] --> MERGE["Clean & Left Join<br/>1,114 Intervals"]
    WSN["Intel Berkeley WSN<br/>2.31M Raw Packets"] --> MERGE
    MERGE --> EDA["Solar PV Physics<br/>& SciPy EDA"]
    MERGE --> ML["Random Forest<br/>Calibration"]
    EDA --> APP["Streamlit Cloud<br/>Dashboard"]
    ML --> APP
```

<p align="center">
  ────────── ❖ ──────────
</p>

## Feature Dictionary & Cross-Dataset Bridge

### NREL Ground-Truth Features (`nrel_2004.csv`)

The three irradiance components and solar zenith angle ($\theta_z$) obey the fundamental solar geometry identity (with $GHI = DNI = DHI = 0$ whenever $\theta_z \ge 90^\circ$):

$$GHI = DHI + DNI \times \cos(\theta_z)$$

| Feature | Unit | Physical Meaning & Pipeline Role |
| :--- | :--- | :--- |
| **`GHI`** | $\text{W/m}^2$ | **Primary ML target.** Total direct + diffuse solar power hitting a horizontal surface. |
| **`DNI`** | $\text{W/m}^2$ | Direct beam radiation perpendicular to the sun's rays; distinguishes clear vs. overcast skies. |
| **`DHI`** | $\text{W/m}^2$ | Atmospheric scattered radiation arriving from the sky dome; sustains PV output on cloudy days. |
| **`solar_zenith_angle`** | Degrees | Angle between directly overhead ($0^\circ$) and the sun; separates daytime ($\theta_z < 90^\circ$) from night. |
| **`nrel_temp`** | $^\circ\text{C}$ | Outdoor ambient temperature used to model rooftop PV cell heating. |
| **`nrel_humidity`** | $\%$ | Outdoor relative humidity ($RH = \frac{e}{e_s(T)} \times 100\%$); correlates with coastal fog/marine layers. |
| **`wind_speed`** | $\text{m/s}$ | Outdoor wind speed at 10 m height (meteorological context). |

### Intel Berkeley WSN Features (`berkeley_wsn.txt` & `mote_locs.txt`)

Telemetry was logged roughly every **31 seconds** across **54 Mica2Dot** motes (Sensirion SHT11 temp/humidity sensors, Taos TSL2550 light photodiodes, ATmega128L battery ADC).

| Feature | Unit | Expected Healthy Range | Pipeline Role |
| :--- | :--- | :--- | :--- |
| **`light`** | Lux | $\ge 0\text{ Lux}$ | Strongest proxy feature for outdoor solar `GHI`. |
| **`temperature`** | $^\circ\text{C}$ | $0^\circ\text{C}\text{ – }50^\circ\text{C}$ | Tracks indoor solar heating; spikes to $\sim 122.15^\circ\text{C}$ under low-voltage ADC failure. |
| **`humidity`** | $\%$ | $0\%\text{ – }100\%$ | Indoor microclimate feature; drops to negative values under ADC corruption. |
| **`voltage`** | Volts | $2.4\text{ V – }3.5\text{ V}$ | Primary hardware health gate; dropping below $2.4\text{ V}$ causes ADC reference drift. |
| **`moteid`, `x`, `y`** | ID, m | IDs `1–54`, $x \in [0,41]$, $y \in [0,32]$ | Filters corrupted node IDs and maps the 54-node lab floorplan topology. |

### How the Two Tables Bridge Together

| Bridge Type | NREL (Left) | WSN (Right) | Handling in Pipeline |
| :--- | :--- | :--- | :--- |
| **Temporal Key** | `Year..Minute` (30-min PST) | `date`, `time` (31-sec) | WSN logs are sorted chronologically and resampled to 30-min aggregates before a Left Join. |
| **Shared Quantity, Different Microclimate** | `nrel_temp`, `nrel_humidity` | `wsn_temp`, `wsn_humidity` | Prefixed separately so outdoor conditions and climate-buffered indoor readings do not collide. |
| **Virtual Sensor Target ↔ Proxy** | `GHI` ($\text{W/m}^2$) | `wsn_light_mean` (Lux) | Non-linear calibration learned by the Random Forest model alongside indoor temp, humidity, and time. |

<p align="center">
  ────────── ❦ ──────────
</p>

## Stage 1: Data Cleaning, Fault Filtering & Temporal Merge

Implemented in `src/01_preprocess_and_merge.py`. Raw WSN logs contain out-of-order timestamps and severe low-voltage ADC saturation faults (most visibly `~122°C` temperature spikes and negative humidity readings when battery voltage drops below `2.4 V`).

```mermaid
flowchart TD
    subgraph NREL ["NREL Ground Truth"]
        L1["Read nrel_2004.csv<br/>Build PST Timestamps"] --> L2["Clip GHI, DNI, DHI >= 0<br/>Slice WSN Date Window"]
    end
    subgraph WSN ["Intel Berkeley WSN"]
        R1["Filter Faults (30.48%)<br/>V: 2.4–3.5V, T: 0–50°C"] --> R2["Sort Chronologically<br/>Resample 31s to 30-min"]
    end
    L2 --> M1["Left Join on 30-min Timestamp<br/>1,198 Overlapping Intervals"]
    R2 --> M1
    M1 --> M2["Interpolate Gaps <= 2h (21 rows)<br/>Drop Long Outages (84 rows) -> 1,114 Clean Rows"]
```

### Cleaning & Merge Summary

* **Raw WSN packets inspected:** `2,313,682`
* **Clean WSN packets retained:** `1,608,565` (**`705,117`** faulty packets removed, or **`30.48%`**)
* **Overlapping NREL window:** `1,198` 30-minute intervals (`2004-02-28 00:30:00` to `2004-03-23 23:00:00`)
* **Gap handling:** `21` short gaps ($\le 4$ intervals / $2\text{ hours}$) filled via time-based linear interpolation; `84` intervals from multi-hour/multi-day outages dropped to prevent artificial drift
* **Final modeling dataset:** **`1,114`** synchronized 30-minute rows

| Fault Category (Non-Exclusive Flags) | Flagged Packets | Filter Rule Applied |
| :--- | ---: | :--- |
| Low or Abnormal Battery Voltage | `695,394` | Keep $2.4\text{ V} \le V \le 3.5\text{ V}$ |
| Extreme Temperature (ADC Saturation) | `408,663` | Keep $0^\circ\text{C} \le T \le 50^\circ\text{C}$ |
| Invalid Relative Humidity | `299,983` | Keep $0\% \le RH \le 100\%$ |
| Missing or Corrupt Fields | `93,879` | Drop rows with any `NaN` in timestamp/telemetry |
| Invalid Mote ID | `10,392` | Keep integer IDs in `[1, 54]` |
| Negative Light Reading | `0` | Keep $\text{light} \ge 0$ |

![Hardware Fault Analysis](outputs/fault_voltage_vs_temp.png)

<p align="center">
  ──────── · ✦ · ────────
</p>

## Stage 2: Solar PV Physics & Exploratory Data Analysis

Implemented in `src/02_eda_and_physics.py`. To translate solar irradiance into practical engineering output, the pipeline models a standard **$10\text{ m}^2$** rooftop silicon PV array (configurable interactively in the Streamlit simulator).

### Rooftop PV Physics Equations

| Parameter | Symbol | Default Value |
| :--- | :---: | :--- |
| Total Panel Area | $A$ | $10.0\text{ m}^2$ |
| Nominal STC Efficiency | $\eta$ | $0.19$ ($19\%$) |
| Thermal Power Coefficient | $\beta$ | $0.004\text{ }^\circ\text{C}^{-1}$ ($-0.4\%/^\circ\text{C}$ above $25^\circ\text{C}$) |
| Nominal Operating Cell Temp | $\text{NOCT}$ | $45.0^\circ\text{C}$ |

1. **PV Cell Operating Temperature ($^\circ\text{C}$):**

$$T_{\text{cell}} = T_{\text{amb}} + \left(\frac{\text{NOCT} - 20}{800}\right) \times GHI$$

2. **Temperature Derating Factor:**

$$f_T = 1 - \beta \left(T_{\text{cell}} - 25\right)$$

3. **Electrical Power Output ($\text{kW}$) & 30-Minute Energy Yield ($\text{kWh}$):**

$$P_{\text{out}} = \max\!\left(0,\; \frac{A \cdot \eta \cdot GHI \cdot f_T}{1000}\right), \qquad E_{30\text{m}} = P_{\text{out}} \times 0.5$$

### Statistical Analysis & Visual Diagnostics

* **SciPy Hypothesis Testing:** Computes both **Pearson $r$** (linear correlation) and **Spearman $\rho$** (monotonic rank correlation) with $p$-values between `GHI` and all WSN/NREL predictors (`data/processed/eda_stats.json`).
* **Generated 400 DPI Visuals (`outputs/`):** Hardware fault proof (`fault_voltage_vs_temp.png`), cross-dataset correlation heatmap (`eda_correlation_heatmap.png`), 24-hour diurnal cycle (`diurnal_irradiance_curve.png`), and the 54-node Intel Berkeley spatial topology map (`wsn_spatial_topology.png`).

<p align="center">
  ──────── · ✦ · ────────
</p>

## Stage 3: Machine Learning Calibration & Model Choice

Implemented in `src/03_train_ml_model.py`.

### Feature Engineering: Cyclical Time Encoding

Raw hour values (`0.0` to `23.5`) introduce an artificial discontinuity at midnight (`23.5` appears numerically far from `0.0`). To preserve circular 24-hour continuity, time of day is projected onto the unit circle:

$$\text{hour\_sin} = \sin\!\left(\frac{2\pi \cdot \text{hour}}{24}\right), \qquad \text{hour\_cos} = \cos\!\left(\frac{2\pi \cdot \text{hour}}{24}\right)$$

The final 5-feature input vector is:

$$X = \left[\;\text{wsn\_light\_mean},\;\; \text{wsn\_temp},\;\; \text{wsn\_humidity},\;\; \text{hour\_sin},\;\; \text{hour\_cos}\;\right] \;\longrightarrow\; y = GHI$$

```mermaid
flowchart LR
    X["5 Input Features<br/>Light, Temp, RH<br/>hour_sin, hour_cos"] --> SP["80/20 Split<br/>random_state=42"]
    SP --> LR["StandardScaler +<br/>Linear Regression"]
    SP --> RF["Random Forest<br/>200 Trees, Depth 12"]
    LR --> EV["Clamp GHI >= 0<br/>Evaluate R², MAE, RMSE"]
    RF --> EV
    EV --> JB["Export Deployed Model<br/>solar_rf_model.joblib"]
```

### Model Selection Rationale

| Model | Configuration | Why It Was Tested / Chosen |
| :--- | :--- | :--- |
| **Linear Regression** *(Baseline)* | `StandardScaler` + `LinearRegression` | Establishes a linear calibration floor. Underfits because indoor fluorescent lights create a non-zero baseline lux floor during mornings/evenings and non-linear daytime saturation. |
| **Random Forest Regressor** *(Selected)* | `n_estimators=200`, `max_depth=12`, `min_samples_leaf=2`, `random_state=42` | Captures non-linear interactions between indoor illuminance, thermal lag, humidity, and solar hour without requiring feature scaling; resistant to residual sensor noise. |

* **Physical Post-Processing:** All raw predictions are clamped via $\hat{y} = \max(0,\; \hat{y}_{\text{raw}})$ to enforce physical non-negativity at night.
* **Metrics & Artifacts:** Exact test-set scores ($R^2$, MAE, RMSE) and Gini feature importances are logged in [`models/model_metrics.json`](models/model_metrics.json), with per-timestamp test predictions stored in [`data/processed/test_predictions.csv`](data/processed/test_predictions.csv).

![Actual vs Predicted GHI](outputs/actual_vs_predicted_ghi.png)

<p align="center">
  ────────── ❦ ──────────
</p>

## Interactive Streamlit Dashboard (`src/app.py`)

Deployed live at [solar-irradiance-nrel-ibl.streamlit.app](https://solar-irradiance-nrel-ibl.streamlit.app) with four interactive views:

1. **Data Pipeline:** Raw vs. cleaned packet metrics, WSN fault breakdown table, ADC saturation proof plot, and merged dataset preview.
2. **EDA & WSN Map:** Diurnal outdoor-vs-indoor light cycle, correlation heatmap, SciPy correlation table, and 54-node lab topology map.
3. **Model Performance:** Linear Regression vs. Random Forest benchmark scorecard, actual-vs-predicted scatter plots, and Gini feature importance.
4. **Live Simulator:** Real-time virtual solar sensor where adjusting WSN Light (Lux), Indoor Temp, Humidity, Hour of Day, Battery Voltage, and PV Array Area dynamically predicts `GHI` ($\text{W/m}^2$), rooftop PV power ($\text{kW}$), and triggers low-voltage hardware fault alerts below $2.4\text{ V}$.

<p align="center">
  ────────── ⁂ ──────────
</p>

## Repository Structure

```text
.
├── notebooks/
│   └── full_pipeline.ipynb             # Self-contained end-to-end walkthrough with inline outputs
├── src/
│   ├── 01_preprocess_and_merge.py      # Raw NREL + WSN cleaning, fault reporting & 30-min Left Join
│   ├── 02_eda_and_physics.py           # PV thermal/power physics, SciPy tests & 400 DPI EDA charts
│   ├── 03_train_ml_model.py            # Feature engineering, LR vs. RF training & model export
│   └── app.py                          # 4-tab interactive Streamlit dashboard
├── data/
│   └── processed/                      # Synchronized CSVs & JSON pipeline reports (raw data gitignored)
├── models/
│   ├── solar_rf_model.joblib           # Serialized Random Forest model bundle
│   └── model_metrics.json              # Benchmark R², MAE, RMSE & feature importances
├── outputs/                            # Publication-grade 400 DPI PNG visualizations
├── requirements.txt                    # Pinned Python dependencies for Streamlit Cloud
├── LICENSE                             # MIT License (source code)
└── README.md
```

---

## Running Locally

### 1. Launch the Dashboard (Uses Included Artifacts)
```bash
git clone [https://github.com/Avijit-1234/solar-irradiance-nrel-ibl.git](https://github.com/Avijit-1234/solar-irradiance-nrel-ibl.git)
cd solar-irradiance-nrel-ibl
pip install -r requirements.txt
streamlit run src/app.py
```

### 2. Re-Run the Full Pipeline From Scratch *(Optional)*
1. Download the raw Intel Berkeley WSN (`berkeley_wsn.txt`, `mote_locs.txt`) and 2004 Berkeley NREL NSRDB (`nrel_2004.csv`) files into `data/raw/`.
2. Either run the modular scripts in order:
   ```bash
   python src/01_preprocess_and_merge.py
   python src/02_eda_and_physics.py
   python src/03_train_ml_model.py
   ```
   or open and execute [`notebooks/full_pipeline.ipynb`](notebooks/full_pipeline.ipynb) for the complete interactive walkthrough.

<p align="center">
  ───── ❦ · ※ · ❦ ─────
</p>