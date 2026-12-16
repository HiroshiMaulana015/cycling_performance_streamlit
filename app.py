# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 21:29:42 2026

@author: user
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ---------------------------------------------------------
# Page Config
# ---------------------------------------------------------
st.set_page_config(
    page_title="Cycling Race Finish vs. DNF Classifier",
    page_icon="🚴",
    layout="wide",
)

DATA_PATH = "data/cycling_rider_clean.csv"
TARGET_COL = "race_status"

CAT_COLS = ["race_type", "gender_category", "terrain_type"]
NUM_COLS = [
    "race_distance_km",
    "elevation_gain_m",
    "maximum_elevation_m",
    "average_gradient_percent",
    "number_of_climbs",
    "temperature_c",
    "relative_humidity_percent",
    "precipitation_mm",
    "wind_speed_kmh",
    "number_of_participants",
    "team_size",
    "rider_age",
]
FEATURE_COLS = CAT_COLS + NUM_COLS


# ---------------------------------------------------------
# Cached Data Loading & Model Training (Leakage-Free)
# ---------------------------------------------------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    # Split BEFORE any imputation, encoding, or feature importance calculation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUM_COLS),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CAT_COLS,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=15,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # Fit strictly on training data (prevents data leakage)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    err = 1.0 - acc
    cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)
    report = classification_report(y_test, y_pred, output_dict=True)

    # Extract Random Forest feature importances from the training-fitted pipeline
    ohe_names = list(
        pipeline.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .named_steps["encoder"]
        .get_feature_names_out(CAT_COLS)
    )
    all_feature_names = NUM_COLS + ohe_names
    importances = pipeline.named_steps["classifier"].feature_importances_
    imp_df = (
        pd.DataFrame({"Feature": all_feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "pipeline": pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "accuracy": acc,
        "error_rate": err,
        "confusion_matrix": cm,
        "report": report,
        "importances": imp_df,
    }


df = load_data(DATA_PATH)
results = train_model(df)
model = results["pipeline"]
acc = results["accuracy"]
err = results["error_rate"]

# ---------------------------------------------------------
# Sidebar: Persistent Model Performance Summary
# ---------------------------------------------------------
with st.sidebar:
    st.header("🚴 Model Summary")
    st.markdown("**Algorithm:** Random Forest Classifier")
    st.markdown("**Split:** 80% Train / 20% Test (Stratified)")
    st.metric("Test Accuracy", f"{acc:.2%}")
    st.metric("Test Error Rate (1 - Accuracy)", f"{err:.2%}")
    st.caption(
        f"Training rows: {len(results['X_train']):,} | "
        f"Test rows: {len(results['X_test']):,}"
    )
    st.divider()
    st.caption(
        "Dataset: Global Cycling Race Performance Dataset (GCRPD, 2021–2023 road race subset)."
    )

# ---------------------------------------------------------
# Main Header & 6 Tabs
# ---------------------------------------------------------
st.title("🚴 Pro Cycling Race Outcome Classifier (Finished vs. DNF)")
st.markdown(
    "An interactive data science workflow predicting whether a professional road cyclist "
    "will **finish** a race/stage or **Did Not Finish (DNF)** based on pre-race course terrain, "
    "weather conditions, and race structure."
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Data Overview",
        "2. Data Visualization",
        "3. Data Pre-processing",
        "4. Feature Importance",
        "5. Classification Model",
        "6. Make a Prediction",
    ]
)

# =========================================================
# TAB 1: DATA OVERVIEW
# =========================================================
with tab1:
    st.header("1. Data Overview & Problem Definition")

    st.markdown(
        """
        **Dataset:** Global Cycling Race Performance Dataset (GCRPD) — 2021–2023 validated road-race subset  
        **Source:** [Kaggle – Global Cycling Race Performance Dataset](https://www.kaggle.com/datasets/subhashb21022/global-cycling-race-performance-dataset)  
        *(Combining Figshare cycling results & GPX terrain profiles, Open-Meteo historical weather, and Wikidata rider demographics.)*

        **Why this topic matters today:**  
        Professional road cycling takes place in unpredictable outdoor conditions where extreme heat, rain, wind, steep climbs, and long distances frequently force riders to abandon mid-race. Predicting DNF (Did Not Finish) risk before a race starts helps **race organizers**, **medical/safety crews**, and **team directors** plan feed zones, broom-wagon support, pacing, and rider rosters more effectively.

        **Unit of observation:** Each row represents **one rider's participation in one professional road race or stage**.
        """
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Target & Predictive Variables")
        st.markdown(f"- **Target variable:** `{TARGET_COL}` (`finished` vs. `DNF`)")
        st.markdown(f"- **Categorical predictors ({len(CAT_COLS)}):** " + ", ".join(f"`{c}`" for c in CAT_COLS))
        st.markdown(f"- **Numeric predictors ({len(NUM_COLS)}):** " + ", ".join(f"`{c}`" for c in NUM_COLS))

    with col_b:
        st.subheader("Dataset Dimensions")
        m1, m2, m3 = st.columns(3)
        m1.metric("Rows", f"{df.shape[0]:,}")
        m2.metric("Columns", df.shape[1])
        m3.metric("Missing Cells", int(df.isnull().sum().sum()))

    st.subheader("Data Preview")
    st.dataframe(df.head(15), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Column Data Types & Missing Values")
        info_df = pd.DataFrame(
            {
                "Data Type": df.dtypes.astype(str),
                "Non-Null Count": df.notnull().sum(),
                "Missing Count": df.isnull().sum(),
            }
        )
        st.dataframe(info_df, use_container_width=True)

    with c2:
        st.subheader("Target Class Distribution")
        class_counts = df[TARGET_COL].value_counts()
        class_pct = df[TARGET_COL].value_counts(normalize=True) * 100
        dist_df = pd.DataFrame({"Count": class_counts, "Percentage (%)": class_pct.round(2)})
        st.dataframe(dist_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(5, 3.2))
        sns.barplot(x=class_counts.index, y=class_counts.values, hue=class_counts.index, palette="Set2", legend=False, ax=ax)
        ax.set_title("Target Variable Distribution (race_status)")
        ax.set_xlabel("Race Status")
        ax.set_ylabel("Number of Rider Observations")
        for i, v in enumerate(class_counts.values):
            ax.text(i, v + max(class_counts.values) * 0.02, f"{v:,}", ha="center", fontweight="bold")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Numeric Summary Statistics (describe)")
    st.dataframe(df[NUM_COLS].describe().round(2), use_container_width=True)


# =========================================================
# TAB 2: DATA VISUALIZATION
# =========================================================
with tab2:
    st.header("2. Exploratory Data Visualization")
    st.write("Explore how course difficulty, weather, and rider variables relate to finishing vs. abandoning a race.")

    # Chart 1: Box Plot across Target Classes
    st.subheader("Chart 1: Box Plot Comparing a Numeric Feature Across Target Classes")
    box_col = st.selectbox("Select numeric feature for Box Plot:", NUM_COLS, index=0, key="box_col")
    c1, c2 = st.columns([2, 1])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df.dropna(subset=[box_col]), x=TARGET_COL, y=box_col, hue=TARGET_COL, palette="Set2", legend=False, ax=ax)
        ax.set_title(f"Distribution of {box_col} by Race Status")
        ax.set_xlabel("Race Status")
        ax.set_ylabel(box_col)
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        st.markdown(
            f"""
            **Interpretation:**  
            This box plot compares the median, interquartile range (IQR), and outliers of `{box_col}` between riders who **finished** and those who recorded a **DNF**.  
            Notice whether the DNF group shifts upward or downward in median value or shows a wider spread with extreme outliers.  
            Features where the two boxes separate visibly carry stronger predictive signal for the classification model, while overlapping distributions suggest the feature mainly helps in combination with others (such as race type or weather).
            """
        )

    st.divider()

    # Chart 2: Histogram
    st.subheader("Chart 2: Histogram of Numeric Variable Distribution")
    hist_col = st.selectbox("Select numeric feature for Histogram:", NUM_COLS, index=1, key="hist_col")
    c1, c2 = st.columns([2, 1])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(data=df.dropna(subset=[hist_col]), x=hist_col, hue=TARGET_COL, bins=30, kde=True, palette="Set2", ax=ax)
        ax.set_title(f"Distribution of {hist_col} by Race Status")
        ax.set_xlabel(hist_col)
        ax.set_ylabel("Count")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        skew_val = df[hist_col].skew()
        st.markdown(
            f"""
            **Interpretation:**  
            This histogram shows the frequency distribution and density curve of `{hist_col}` (skewness = **{skew_val:.2f}**), overlaid by `race_status`.  
            Right-skewed variables such as elevation gain, precipitation, or number of climbs reflect that most races take place under moderate conditions while a smaller tail of extreme mountain or rainy stages exists.  
            Checking skewness and spread helps us decide on appropriate imputation (median over mean for skewed columns) and whether scaling is required.
            """
        )

    st.divider()

    # Chart 3: Scatter Plot
    st.subheader("Chart 3: Scatter Plot of Two Numeric Variables Colored by Target")
    sc1, sc2 = st.columns(2)
    x_col = sc1.selectbox("X-axis variable:", NUM_COLS, index=0, key="scat_x")
    y_col = sc2.selectbox("Y-axis variable:", NUM_COLS, index=1, key="scat_y")

    c1, c2 = st.columns([2, 1])
    with c1:
        sample_plot = df.dropna(subset=[x_col, y_col]).sample(min(2500, len(df)), random_state=42)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(
            data=sample_plot,
            x=x_col,
            y=y_col,
            hue=TARGET_COL,
            alpha=0.55,
            palette="Set2",
            ax=ax,
        )
        ax.set_title(f"{y_col} vs. {x_col} Colored by Race Status (Sample of {len(sample_plot):,} rows)")
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        st.markdown(
            f"""
            **Interpretation:**  
            This scatter plot illustrates the joint relationship between `{x_col}` and `{y_col}`, colored by whether the rider finished or abandoned.  
            When the two classes overlap in a 2D plane rather than forming cleanly separated clusters, it indicates that simple linear boundaries are insufficient for accurate classification.  
            This non-linear overlap motivates using a tree-based ensemble like **Random Forest**, which can combine terrain, weather, and categorical race-type rules simultaneously.
            """
        )


# =========================================================
# TAB 3: DATA PRE-PROCESSING
# =========================================================
with tab3:
    st.header("3. Data Pre-processing & Scale Check")
    st.info(
        "**Data Leakage Prevention:** The demonstrations below illustrate each pre-processing step on the dataset for transparency. "
        "During actual model training (Tab 5) and prediction (Tab 6), all data-dependent steps (imputation and categorical encoding) "
        "are fitted **strictly on the training set** inside a `scikit-learn` `Pipeline`."
    )

    # Technique 1: Missing Value Detection & Median Imputation
    st.subheader("Technique 1: Missing Value Detection & Median Imputation")
    missing_before = df[FEATURE_COLS].isnull().sum()
    missing_cols = missing_before[missing_before > 0]

    if len(missing_cols) > 0:
        st.write(
            "Some predictors (such as `rider_age` when Wikidata birthdates are unavailable) contain genuine missing values. "
            "Because scikit-learn classifiers cannot handle `NaN` values directly and age/team size distributions can be skewed, "
            "we apply **median imputation** for numeric features (and most-frequent imputation for categoricals) inside the training pipeline."
        )
        demo_df = df[FEATURE_COLS].copy()
        for col in missing_cols.index:
            if col in NUM_COLS:
                demo_df[col] = demo_df[col].fillna(demo_df[col].median())
            else:
                demo_df[col] = demo_df[col].fillna(demo_df[col].mode()[0])

        before_after_missing = pd.DataFrame(
            {
                "Missing Before": missing_before[missing_cols.index],
                "Missing After": demo_df[missing_cols.index].isnull().sum(),
                "Fill Value (Demo Median/Mode)": [
                    round(df[c].median(), 2) if c in NUM_COLS else df[c].mode()[0]
                    for c in missing_cols.index
                ],
            }
        )
        st.dataframe(before_after_missing, use_container_width=True)
    else:
        st.write("This dataset contains **0 missing values** across all selected predictors. A `SimpleImputer` is still kept in the Pipeline as a safeguard for unseen inputs.")

    st.divider()

    # Technique 2: Correlation Analysis & Heatmap
    st.subheader("Technique 2: Correlation Analysis of Numeric Predictors")
    c1, c2 = st.columns([2, 1])
    with c1:
        corr = df[NUM_COLS].corr()
        fig, ax = plt.subplots(figsize=(8.5, 6))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=ax, annot_kws={"size": 8})
        ax.set_title("Pearson Correlation Heatmap (Numeric Predictors)")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        st.markdown(
            """
            **Interpretation:**  
            The correlation heatmap checks for redundant numeric variables before modeling.  
            Terrain metrics such as `elevation_gain_m`, `average_gradient_percent`, `maximum_elevation_m`, and `number_of_climbs` show moderate-to-strong positive correlations because mountainous routes naturally combine more climbing and steeper gradients.  
            Weather variables (`temperature_c`, `relative_humidity_percent`, `precipitation_mm`, `wind_speed_kmh`) are largely independent of course distance, providing distinct environmental signal. Because no pair is perfectly redundant ($|r| < 0.95$) and Random Forest handles correlated predictors gracefully, we retain all numeric features.
            """
        )

    st.divider()

    # Technique 3: Categorical Encoding (One-Hot Encoding)
    st.subheader("Technique 3: Categorical Variable Encoding (One-Hot Encoding)")
    st.write(
        "The predictors `race_type`, `gender_category`, and `terrain_type` are nominal text categories with no intrinsic numerical order. "
        "We apply **One-Hot Encoding** (`OneHotEncoder(handle_unknown='ignore')`) so each category becomes a binary indicator without introducing artificial ordinal rankings."
    )
    e1, e2 = st.columns(2)
    with e1:
        st.caption("Before Encoding (Raw Categorical Columns)")
        st.dataframe(df[CAT_COLS].head(5), use_container_width=True)
    with e2:
        st.caption("After One-Hot Encoding (Binary Columns)")
        ohe_demo = pd.get_dummies(df[CAT_COLS].head(5), dtype=int)
        st.dataframe(ohe_demo, use_container_width=True)

    st.divider()

    # Scale Check
    st.subheader("Scale Check & Normalization Decision")
    scale_summary = df[NUM_COLS].agg(["min", "median", "max", "std"]).T.round(2)
    st.dataframe(scale_summary, use_container_width=True)
    st.markdown(
        """
        **Decision: Normalization / Standardization is NOT applied for our Random Forest model.**  
        As shown in the table above, numeric features operate on very different scales—for example, `elevation_gain_m` spans thousands of meters while `average_gradient_percent` and `precipitation_mm` lie in single or double digits.  
        If we had chosen a distance-based algorithm like **k-Nearest Neighbors (kNN)**, standardizing these features with `StandardScaler` inside the `Pipeline` would be mandatory so large-scale variables do not dominate Euclidean distances.  
        However, because our Tab 5 classifier is a **Random Forest** (a tree-based ensemble that splits one feature at a time using rank-order thresholds), it is **invariant to monotonic feature scaling**, making normalization unnecessary while keeping feature thresholds directly interpretable.
        """
    )


# =========================================================
# TAB 4: FEATURE IMPORTANCE & SELECTION
# =========================================================
with tab4:
    st.header("4. Feature Importance & Selection (Training Set Only)")
    st.write(
        "To evaluate which pre-race variables contribute most to predicting **Finished vs. DNF**, "
        "we compute **Random Forest Feature Importances** (mean decrease in impurity) using the "
        "model fitted **exclusively on the training set** (`X_train`, `y_train`) to avoid data leakage. "
        "Random Forest importance is well suited here because our dataset combines continuous numeric metrics and one-hot encoded categoricals with non-linear interactions."
    )

    imp_df = results["importances"].copy()
    imp_df["Importance (%)"] = (imp_df["Importance"] * 100).round(2)

    c1, c2 = st.columns([1.4, 1])
    with c1:
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        sns.barplot(
            data=imp_df.head(15),
            x="Importance",
            y="Feature",
            hue="Feature",
            palette="viridis",
            legend=False,
            ax=ax,
        )
        ax.set_title("Top 15 Feature Importances (Random Forest, Training Set)")
        ax.set_xlabel("Importance Score (Mean Decrease in Impurity)")
        ax.set_ylabel("Feature")
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.subheader("Sorted Feature Importance Table")
        st.dataframe(imp_df[["Feature", "Importance (%)"]], use_container_width=True, height=420)

    top_3 = imp_df["Feature"].head(3).tolist()
    bottom_2 = imp_df["Feature"].tail(2).tolist()
    st.markdown(
        f"""
        **Interpretation of Ranking:**  
        - **Most influential features:** `{top_3[0]}`, `{top_3[1]}`, and `{top_3[2]}` rank at the top. In professional road cycling, race structure (`race_type`—one-day races see much higher abandonment than stage races because dropped riders do not need to finish to stay in a multi-day GC), total distance, elevation/gradient demands, peloton size, and weather directly drive physical fatigue and abandonment.  
        - **Least influential features:** `{bottom_2[0]}` and `{bottom_2[1]}` contribute the least relative signal once broader course and race-type context are known.  
        - **Link to Tab 2:** This aligns with our exploratory plots, where no single numeric variable cleanly separated the two classes on its own—instead, multiple course, weather, and race-type features combine to explain DNF risk.
        """
    )


# =========================================================
# TAB 5: CLASSIFICATION MODEL
# =========================================================
with tab5:
    st.header("5. Classification Model (Random Forest Pipeline)")

    m_col1, m_col2 = st.columns([2, 1])

    with m_col1:
        st.subheader("Model Setup & Algorithm Choice")
        st.markdown(
            """
            - **Train/Test Split:** 80% training / 20% testing (`random_state=42`, `stratify=y`) to preserve the exact `finished` vs. `DNF` ratio in both splits.
            - **Leakage-Free Pipeline:** `ColumnTransformer` (median imputation for numeric features + mode imputation and `OneHotEncoder(handle_unknown='ignore')` for categoricals) chained directly into `RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42)`.
            - **Why Random Forest?**  
              1. Handles mixed numeric and one-hot encoded categorical predictors without requiring feature scaling (matching our Tab 3 scale check).  
              2. Captures non-linear interactions common in cycling—such as heavy rain combined with steep gradients or long one-day races.  
              3. Resistant to outliers and overfitting when tree depth is regularized (`max_depth=15`).
            """
        )

        st.subheader("Confusion Matrix (Test Set)")
        cm = results["confusion_matrix"]
        classes = list(model.classes_)
        fig, ax = plt.subplots(figsize=(5, 3.8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=classes,
            yticklabels=classes,
            ax=ax,
        )
        ax.set_title("Confusion Matrix on Held-Out Test Set")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        st.pyplot(fig)
        plt.close(fig)

    with m_col2:
        st.subheader("Test Set Performance")
        st.metric("Test Accuracy", f"{acc:.2%}")
        st.metric("Error Rate (1 - Accuracy)", f"{err:.2%}")

        st.markdown("**Per-Class Metrics:**")
        rep_df = pd.DataFrame(results["report"]).T.loc[classes, ["precision", "recall", "f1-score", "support"]]
        rep_df["support"] = rep_df["support"].astype(int)
        st.dataframe(rep_df.round(3), use_container_width=True)


# =========================================================
# TAB 6: MAKE A PREDICTION
# =========================================================
with tab6:
    st.header("6. Predict Rider Race Outcome")
    st.write(
        "Enter the pre-race course, weather, and rider parameters below. "
        "Your inputs pass through the exact same fitted `Pipeline` used during evaluation."
    )

    form_col, info_col = st.columns([2.2, 1])

    with info_col:
        st.subheader("Model Reliability")
        st.metric("Test Accuracy", f"{acc:.2%}")
        st.metric("Error Rate (1 - Accuracy)", f"{err:.2%}")
        st.caption(
            "Predictions are probabilistic estimates from historical 2021–2023 professional road races "
            "and do not account for mid-race crashes or mechanical failures."
        )

    with form_col:
        with st.form("prediction_form"):
            st.subheader("Race & Rider Inputs")

            r1c1, r1c2, r1c3 = st.columns(3)
            race_type = r1c1.selectbox("Race Type", sorted(df["race_type"].dropna().unique()))
            gender_category = r1c2.selectbox("Gender Category", sorted(df["gender_category"].dropna().unique()))
            terrain_type = r1c3.selectbox("Terrain Type", sorted(df["terrain_type"].dropna().unique()))

            r2c1, r2c2, r2c3 = st.columns(3)
            race_distance_km = r2c1.slider(
                "Race Distance (km)",
                min_value=float(df["race_distance_km"].min()),
                max_value=float(df["race_distance_km"].max()),
                value=float(df["race_distance_km"].median()),
            )
            elevation_gain_m = r2c2.slider(
                "Elevation Gain (m)",
                min_value=float(df["elevation_gain_m"].min()),
                max_value=float(df["elevation_gain_m"].max()),
                value=float(df["elevation_gain_m"].median()),
            )
            maximum_elevation_m = r2c3.slider(
                "Max Elevation (m)",
                min_value=float(df["maximum_elevation_m"].min()),
                max_value=float(df["maximum_elevation_m"].max()),
                value=float(df["maximum_elevation_m"].median()),
            )

            r3c1, r3c2, r3c3 = st.columns(3)
            average_gradient_percent = r3c1.slider(
                "Average Gradient (%)",
                min_value=float(df["average_gradient_percent"].min()),
                max_value=float(df["average_gradient_percent"].max()),
                value=float(df["average_gradient_percent"].median()),
            )
            number_of_climbs = r3c2.number_input(
                "Number of Categorized Climbs",
                min_value=0,
                max_value=int(df["number_of_climbs"].max()),
                value=int(df["number_of_climbs"].median()),
                step=1,
            )
            temperature_c = r3c3.slider(
                "Temperature (°C)",
                min_value=float(df["temperature_c"].min()),
                max_value=float(df["temperature_c"].max()),
                value=float(df["temperature_c"].median()),
            )

            r4c1, r4c2, r4c3 = st.columns(3)
            relative_humidity_percent = r4c1.slider(
                "Relative Humidity (%)",
                min_value=float(df["relative_humidity_percent"].min()),
                max_value=float(df["relative_humidity_percent"].max()),
                value=float(df["relative_humidity_percent"].median()),
            )
            precipitation_mm = r4c2.slider(
                "Precipitation (mm)",
                min_value=float(df["precipitation_mm"].min()),
                max_value=float(df["precipitation_mm"].max()),
                value=float(df["precipitation_mm"].median()),
            )
            wind_speed_kmh = r4c3.slider(
                "Wind Speed (km/h)",
                min_value=float(df["wind_speed_kmh"].min()),
                max_value=float(df["wind_speed_kmh"].max()),
                value=float(df["wind_speed_kmh"].median()),
            )

            r5c1, r5c2, r5c3 = st.columns(3)
            number_of_participants = r5c1.number_input(
                "Number of Participants",
                min_value=int(df["number_of_participants"].min()),
                max_value=int(df["number_of_participants"].max()),
                value=int(df["number_of_participants"].median()),
                step=1,
            )
            team_size = r5c2.number_input(
                "Team Size",
                min_value=1,
                max_value=int(df["team_size"].dropna().max()),
                value=int(df["team_size"].dropna().median()),
                step=1,
            )
            rider_age = r5c3.slider(
                "Rider Age (years)",
                min_value=18.0,
                max_value=45.0,
                value=float(df["rider_age"].dropna().median()),
                step=0.5,
            )

            submitted = st.form_submit_button("Predict Race Outcome", type="primary")

        if submitted:
            input_df = pd.DataFrame(
                [
                    {
                        "race_type": race_type,
                        "gender_category": gender_category,
                        "terrain_type": terrain_type,
                        "race_distance_km": race_distance_km,
                        "elevation_gain_m": elevation_gain_m,
                        "maximum_elevation_m": maximum_elevation_m,
                        "average_gradient_percent": average_gradient_percent,
                        "number_of_climbs": number_of_climbs,
                        "temperature_c": temperature_c,
                        "relative_humidity_percent": relative_humidity_percent,
                        "precipitation_mm": precipitation_mm,
                        "wind_speed_kmh": wind_speed_kmh,
                        "number_of_participants": number_of_participants,
                        "team_size": team_size,
                        "rider_age": rider_age,
                    }
                ]
            )

            pred = model.predict(input_df)[0]
            probs = model.predict_proba(input_df)[0]
            prob_map = dict(zip(model.classes_, probs))

            if pred == "finished":
                st.success(f"### Predicted Outcome: **Finished** ({prob_map['finished']:.1%} probability)")
            else:
                st.error(f"### Predicted Outcome: **DNF (Did Not Finish)** ({prob_map['DNF']:.1%} probability)")

            prob_df = pd.DataFrame(
                {
                    "Outcome": list(prob_map.keys()),
                    "Probability (%)": [round(p * 100, 2) for p in prob_map.values()],
                }
            )
            st.dataframe(prob_df, use_container_width=True)