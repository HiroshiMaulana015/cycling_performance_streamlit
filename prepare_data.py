# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 21:17:05 2026

@author: user
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Automatically find cycling_master_dataset.csv inside your Downloads folder
base = r"C:\Users\user\Downloads\cycling_data_set"
raw_file = None
for root, _, files in os.walk(base):
    if "cycling_master_dataset.csv" in files:
        raw_file = os.path.join(root, "cycling_master_dataset.csv")
        break

if raw_file is None:
    raise FileNotFoundError(f"cycling_master_dataset.csv not found inside {base}")

print("Reading:", raw_file)
out_path = r"data\cycling_rider_clean.csv"

# 2. Read ONLY the columns we need (saves RAM and time)
use_cols = [
    "race_year", "race_date", "race_type", "race_format", "gender_category",
    "terrain_type", "race_distance_km", "elevation_gain_m", "maximum_elevation_m",
    "average_gradient_percent", "number_of_climbs",
    "temperature_c", "relative_humidity_percent", "precipitation_mm", "wind_speed_kmh",
    "number_of_participants", "team_size", "date_of_birth",
    "race_status", "data_quality_flag"
]

df = pd.read_csv(raw_file, usecols=use_cols, low_memory=False)
print("Raw loaded shape:", df.shape)

# 3. Filter to validated road races (2021–2023 has complete GPX + weather)
df = df[
    (df["data_quality_flag"] == "OK")
    & (df["race_format"] == "road_race")
    & (df["race_status"].isin(["finished", "DNF"]))
    & (df["race_year"] >= 2021)
].copy()

# 4. Compute rider age at race date (leaves NaN where DOB is missing -> great for Tab 3 imputation)
race_dt = pd.to_datetime(df["race_date"], errors="coerce")
dob_dt = pd.to_datetime(df["date_of_birth"], errors="coerce")
df["rider_age"] = ((race_dt - dob_dt).dt.days / 365.25).round(1)
df.loc[(df["rider_age"] < 17) | (df["rider_age"] > 50), "rider_age"] = None

# 5. Drop rows missing core terrain/weather, then drop helper columns
df = df.dropna(subset=["race_distance_km", "elevation_gain_m", "temperature_c", "terrain_type"])
df = df.drop(columns=["race_year", "race_date", "race_format", "date_of_birth", "data_quality_flag"])

# 6. Stratified sample to 10,000 rows so the CSV stays ~1 MB for GitHub & Streamlit Cloud
if len(df) > 10000:
    df, _ = train_test_split(
        df, train_size=10000, stratify=df["race_status"], random_state=42
    )

df = df.reset_index(drop=True)
os.makedirs(os.path.dirname(out_path), exist_ok=True)
df.to_csv(out_path, index=False)

size_mb = os.path.getsize(out_path) / (1024 * 1024)
print(f"Saved: {os.path.abspath(out_path)} ({size_mb:.2f} MB) | Shape: {df.shape}")
print("\nTarget distribution:\n", df["race_status"].value_counts(normalize=True).round(3))
print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])