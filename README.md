# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 21:30:04 2026

@author: user
"""

# Pro Cycling Race Outcome Classifier (Finished vs. DNF)

**Student Name:** Hiroshi Maulana  
**Student Number:** 0515230036 
**Course:** Programming for Data Science — Term Project  
**Live App:** [https://cyclingperformance-app.streamlit.app](https://cyclingperformance-app.streamlit.app)

## Project Overview
This interactive Streamlit web application walks through a complete, leakage-free classification workflow predicting whether a professional road cyclist will **finish** a race/stage or record a **DNF (Did Not Finish)** using pre-race course terrain, weather conditions, and race structure.

## Dataset Description & Preparation
- **Dataset:** Global Cycling Race Performance Dataset (GCRPD, 2010–2026)
- **Source:** [Kaggle – Global Cycling Race Performance Dataset](https://www.kaggle.com/datasets/subhashb21022/global-cycling-race-performance-dataset)
- **Preparation (`prepare_data.py`):** Because the raw `cycling_master_dataset.csv` exceeds 100 MB (806,189 rows), `prepare_data.py` filters the dataset to validated (`data_quality_flag == "OK"`), 2021–2023 professional road races with `race_status` in `["finished", "DNF"]`, removes all post-race leakage columns (such as finishing position, time, and speed), computes `rider_age` from birth date, and takes a reproducible 10,000-row stratified sample (`random_state=42`) saved to `data/cycling_rider_clean.csv`.

## How to Run Locally
```bash
git clone [https://github.com/](https://github.com/)HiroshiMaulana015/cycling_performance_streamlit.git
cd cycling_performance_streamlit
pip install -r requirements.txt
streamlit run app.py

## References
- Subhash B., *Global Cycling Race Performance Dataset (GCRPD)*, Kaggle: https://www.kaggle.com/datasets/subhashb21022/global-cycling-race-performance-dataset (aggregating Figshare Cycling Analytics Data Sets, Open-Meteo Historical Weather API, and Wikidata SPARQL under CC BY 4.0 / CC0 1.0 licenses).
- Streamlit Documentation: https://docs.streamlit.io
- scikit-learn Documentation (`Pipeline`, `ColumnTransformer`, `RandomForestClassifier`): https://scikit-learn.org/stable/

## AI Use Statement
- **Tool Used:** Gemini
- **How It Was Used:** Assisted with dataset selection, data-cleaning script debugging, structuring the 6-tab Streamlit layout, and troubleshooting Python/Git steps.
- **Verification:** All data filtering, leakage-free pipeline code, model metrics, and visualizations were run locally in Spyder/Streamlit, inspected against the actual dataset outputs, and verified in the deployed application.