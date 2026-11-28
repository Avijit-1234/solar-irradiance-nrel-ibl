# Virtual Solar Irradiance Sensor & PV Analytics

**Live App:** [solar-irradiance-nrel-ibl.streamlit.app](https://solar-irradiance-nrel-ibl.streamlit.app)

A Python data analytics and machine learning pipeline that calibrates low-cost Wireless Sensor Network (WSN) telemetry into solar Global Horizontal Irradiance (GHI, W/m²) and rooftop photovoltaic (PV) power estimates using a Random Forest model.

*Course:* EC105203FC (Data Analytics Project) — Group: 12, 14, 15, 98

---

## Datasets & Attribution

Raw datasets are excluded from this repository due to file size limits (`data/raw/` is listed in `.gitignore`). All processed artifacts required to run the dashboard are included in `data/processed/`, `models/`, and `outputs/`.

1. **Intel Berkeley Research Lab Sensor Data (2004)**
   * **Source:** Samuel Madden, MIT CSAIL — [Intel Lab Data](http://db.csail.mit.edu/labdata/labdata.html)
   * **Description:** ~2.31 million time-stamped telemetry packets (temperature, humidity, light, battery voltage) collected from 54 Mica2Dot wireless sensor motes between February 28 and April 5, 2004.
   * **Usage:** Cleaned for low-voltage ADC saturation faults and aggregated into 30-minute windows.

2. **NREL National Solar Radiation Database (NSRDB)**
   * **Source:** National Renewable Energy Laboratory (NREL) — [NSRDB Data Viewer](https://nsrdb.nrel.gov/)
   * **Description:** 30-minute ground-truth solar irradiance records (GHI, DNI, DHI) for Berkeley, CA (2004), temporally aligned with the WSN window.

---

## License & Usage Terms

* **Source Code (`src/`):** Licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
* **Datasets:** The MIT License applies strictly to the code and analysis scripts in this repository. The underlying Intel Berkeley WSN and NREL NSRDB datasets remain subject to their respective original academic and public-domain terms.

<p align="center">
  ────────── ❦ ──────────
</p>
