# Exoplanet Transit Vetting — Streamlit App

Interactive Streamlit application for exploring and vetting exoplanet transit candidates using pre-trained **Untuned** and **Tuned Random Forest** pipelines exported from Google Colab.

## Features
- **Executive Dashboard:** KPI summary, model comparison, and interactive probability-threshold tuning.
- **Candidate Inspector:** Single-target transit vetting with manual parameter controls and missing-flag (`NaN`) testing.
- **Batch Processor:** CSV screening with downloadable vetting results.
- **Diagnostic Views:** Feature importance, threshold sensitivity, and vetting-flag behavior.

## Project Structure
```text
exoplanet-streamlit-app/
├── .streamlit/
│   └── config.toml
├── artifacts/
│   ├── .gitkeep
│   └── exoplanet_bundle.joblib   # Place exported bundle here (or host via Releases)
├── app.py
├── .gitignore
├── README.md
└── requirements.txt
