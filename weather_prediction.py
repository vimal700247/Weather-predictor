"""
Weather Prediction System — End-to-End Data Science & ML Pipeline.

Combines two AI concepts:
1. Gaussian Naive Bayes (GaussianNB) trained on meteorological features.
2. Explicit Bayes' Theorem computation for conditional rain probabilities.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RANDOM_SEED = 42
FEATURE_COLUMNS = [
    "Temperature_C",
    "Humidity_Pct",
    "Wind_Speed_kmh",
    "Pressure_hPa",
]
TARGET_COLUMN = "Weather"
CLASSES = ["Sunny", "Cloudy", "Rainy"]

BASE_DIR = Path(__file__).resolve().parent
CHARTS_DIR = BASE_DIR / "static" / "charts"
MODEL_PATH = BASE_DIR / "model.joblib"
ENCODER_PATH = BASE_DIR / "encoder.joblib"
OPTIONAL_CSV_PATH = BASE_DIR / "seattle-weather.csv"


def generate_synthetic_weather_data(
    n_samples: int = 500, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Generate a realistic meteorological dataset with Sunny, Cloudy, and Rainy classes."""
    rng = np.random.default_rng(seed)

    # Balanced-realistic class counts summing to n_samples
    n_sunny = int(round(n_samples * 0.40))
    n_cloudy = int(round(n_samples * 0.32))
    n_rainy = n_samples - n_sunny - n_cloudy

    specs = {
        "Sunny": {
            "count": n_sunny,
            "temp": (28.0, 4.2, 12.0, 42.0),
            "humidity": (42.0, 10.0, 15.0, 74.0),
            "wind": (11.0, 4.0, 2.0, 32.0),
            "pressure": (1020.0, 4.0, 1008.0, 1034.0),
        },
        "Cloudy": {
            "count": n_cloudy,
            "temp": (20.0, 3.8, 6.0, 33.0),
            "humidity": (66.0, 9.0, 38.0, 86.0),
            "wind": (16.5, 5.0, 3.0, 40.0),
            "pressure": (1013.0, 4.2, 1000.0, 1025.0),
        },
        "Rainy": {
            "count": n_rainy,
            "temp": (15.0, 3.8, 2.0, 27.0),
            "humidity": (86.0, 6.5, 65.0, 100.0),
            "wind": (23.0, 6.0, 6.0, 52.0),
            "pressure": (1004.0, 4.8, 988.0, 1018.0),
        },
    }

    frames: list[pd.DataFrame] = []
    for weather_label, cfg in specs.items():
        cnt = cfg["count"]
        temp = np.clip(
            rng.normal(cfg["temp"][0], cfg["temp"][1], cnt),
            cfg["temp"][2],
            cfg["temp"][3],
        )
        humidity = np.clip(
            rng.normal(cfg["humidity"][0], cfg["humidity"][1], cnt),
            cfg["humidity"][2],
            cfg["humidity"][3],
        )
        wind = np.clip(
            rng.normal(cfg["wind"][0], cfg["wind"][1], cnt),
            cfg["wind"][2],
            cfg["wind"][3],
        )
        pressure = np.clip(
            rng.normal(cfg["pressure"][0], cfg["pressure"][1], cnt),
            cfg["pressure"][2],
            cfg["pressure"][3],
        )
        frames.append(
            pd.DataFrame(
                {
                    "Temperature_C": np.round(temp, 2),
                    "Humidity_Pct": np.round(humidity, 2),
                    "Wind_Speed_kmh": np.round(wind, 2),
                    "Pressure_hPa": np.round(pressure, 2),
                    TARGET_COLUMN: weather_label,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def load_or_generate_dataset(csv_path: Path = OPTIONAL_CSV_PATH) -> tuple[pd.DataFrame, str]:
    """Load an optional seattle-weather.csv drop-in, or generate the 500-row dataset."""
    if csv_path.exists():
        raw = pd.read_csv(csv_path)
        if set(FEATURE_COLUMNS + [TARGET_COLUMN]).issubset(raw.columns):
            df = raw[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
            return df, f"Loaded custom dataset from {csv_path.name}"

        # Support standard Kaggle seattle-weather.csv schema
        if {"temp_max", "temp_min", "wind", "weather"}.issubset(raw.columns):
            rng = np.random.default_rng(RANDOM_SEED)
            weather_map = {
                "sun": "Sunny",
                "sunny": "Sunny",
                "fog": "Cloudy",
                "cloudy": "Cloudy",
                "drizzle": "Rainy",
                "rain": "Rainy",
                "rainy": "Rainy",
                "snow": "Rainy",
            }
            mapped_weather = raw["weather"].astype(str).str.lower().map(weather_map).fillna("Cloudy")
            temp_c = ((raw["temp_max"] + raw["temp_min"]) / 2.0).round(2)
            wind_kmh = (raw["wind"] * 3.6).round(2)

            # Synthesize realistic Humidity_Pct & Pressure_hPa if absent in CSV
            humidity = np.where(
                mapped_weather == "Rainy",
                rng.normal(86, 6, len(raw)),
                np.where(mapped_weather == "Cloudy", rng.normal(66, 9, len(raw)), rng.normal(44, 10, len(raw))),
            )
            pressure = np.where(
                mapped_weather == "Rainy",
                rng.normal(1004, 4.5, len(raw)),
                np.where(mapped_weather == "Cloudy", rng.normal(1013, 4.0, len(raw)), rng.normal(1020, 4.0, len(raw))),
            )
            df = pd.DataFrame(
                {
                    "Temperature_C": temp_c,
                    "Humidity_Pct": np.round(np.clip(humidity, 15.0, 100.0), 2),
                    "Wind_Speed_kmh": wind_kmh,
                    "Pressure_hPa": np.round(np.clip(pressure, 985.0, 1035.0), 2),
                    TARGET_COLUMN: mapped_weather,
                }
            )
            return df, f"Loaded and adapted {csv_path.name}"

    return generate_synthetic_weather_data(n_samples=500, seed=RANDOM_SEED), "Generated 500-row synthetic meteorological dataset (seed=42)"


def inject_raw_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Intentionally inject 4 missing values and 2 extreme temperature outliers."""
    corrupted = df.copy()

    # 4 missing values across the 4 numerical features
    corrupted.loc[12, "Temperature_C"] = np.nan
    corrupted.loc[87, "Humidity_Pct"] = np.nan
    corrupted.loc[214, "Wind_Speed_kmh"] = np.nan
    corrupted.loc[356, "Pressure_hPa"] = np.nan

    # 2 extreme temperature outliers (well outside realistic IQR bounds)
    corrupted.loc[45, "Temperature_C"] = -42.5
    corrupted.loc[301, "Temperature_C"] = 84.0
    return corrupted


def preprocess_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    """Run missing-value median imputation, IQR outlier removal on Temperature_C, and LabelEncoder."""
    print("=" * 70)
    print("STEP 1: DATA LOADING & PREPROCESSING")
    print("=" * 70)
    print(f"Raw dataset shape: {raw_df.shape}")
    print("\nMissing values detected per column:")
    print(raw_df.isna().sum().to_string())

    # 1. Median imputation for missing numerical values
    df_imputed = raw_df.copy()
    for col in FEATURE_COLUMNS:
        missing_count = int(df_imputed[col].isna().sum())
        if missing_count > 0:
            median_val = float(df_imputed[col].median())
            df_imputed[col] = df_imputed[col].fillna(median_val)
            print(f"  -> Imputed {missing_count} missing value(s) in '{col}' with median = {median_val:.2f}")

    # 2. Outlier detection & removal using IQR method on Temperature_C
    q1 = float(df_imputed["Temperature_C"].quantile(0.25))
    q3 = float(df_imputed["Temperature_C"].quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_mask = (df_imputed["Temperature_C"] < lower_bound) | (
        df_imputed["Temperature_C"] > upper_bound
    )
    outliers_df = df_imputed.loc[outlier_mask, ["Temperature_C", TARGET_COLUMN]]
    print(
        f"\nIQR Outlier Detection on 'Temperature_C': "
        f"Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}, "
        f"Valid Range=[{lower_bound:.2f}, {upper_bound:.2f}]"
    )
    print(f"Detected {len(outliers_df)} outlier row(s):")
    if not outliers_df.empty:
        print(outliers_df.to_string())

    df_clean = df_imputed.loc[~outlier_mask].reset_index(drop=True)

    # 3. Target encoding using LabelEncoder
    encoder = LabelEncoder()
    df_clean["Weather_Encoded"] = encoder.fit_transform(df_clean[TARGET_COLUMN])
    mapping = {cls: int(idx) for idx, cls in enumerate(encoder.classes_)}
    print(f"\nLabelEncoder class mapping: {mapping}")

    print(f"\nCleaned dataset shape: {df_clean.shape}")
    print("\nDescriptive statistics (cleaned numerical features):")
    print(df_clean[FEATURE_COLUMNS].describe().round(2).to_string())

    print("\nClass distribution (cleaned dataset):")
    counts = df_clean[TARGET_COLUMN].value_counts()
    for cls_name, cnt in counts.items():
        pct = (cnt / len(df_clean)) * 100.0
        print(f"  - {cls_name:<8s}: {cnt:3d} ({pct:5.1f}%)")

    return df_clean, encoder


def generate_eda_charts(df: pd.DataFrame, charts_dir: Path = CHARTS_DIR) -> None:
    """Create and save publication-ready EDA charts at 200 DPI."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    palette = {"Sunny": "#F59E0B", "Cloudy": "#64748B", "Rainy": "#2563EB"}
    order = [c for c in CLASSES if c in df[TARGET_COLUMN].unique()]

    # 1. Class Distribution Countplot
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    sns.countplot(
        data=df,
        x=TARGET_COLUMN,
        hue=TARGET_COLUMN,
        order=order,
        hue_order=order,
        palette=palette,
        legend=False,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=4, fontsize=11, fontweight="bold")
    ax.set_title("Weather Class Distribution", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Weather Class", fontsize=11)
    ax.set_ylabel("Number of Observations", fontsize=11)
    ax.set_ylim(0, df[TARGET_COLUMN].value_counts().max() * 1.15)
    fig.tight_layout()
    fig.savefig(charts_dir / "eda_class_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Correlation Heatmap of the 4 Numerical Features
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    corr = df[FEATURE_COLUMNS].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.8,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=14)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(charts_dir / "eda_correlation_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Side-by-Side Boxplots of Humidity_Pct and Pressure_hPa by Weather Class
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    sns.boxplot(
        data=df,
        x=TARGET_COLUMN,
        y="Humidity_Pct",
        hue=TARGET_COLUMN,
        order=order,
        hue_order=order,
        palette=palette,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Humidity (%) by Weather Class", fontsize=13, fontweight="bold", pad=10)
    axes[0].set_xlabel("Weather Class", fontsize=11)
    axes[0].set_ylabel("Humidity (%)", fontsize=11)

    sns.boxplot(
        data=df,
        x=TARGET_COLUMN,
        y="Pressure_hPa",
        hue=TARGET_COLUMN,
        order=order,
        hue_order=order,
        palette=palette,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Atmospheric Pressure (hPa) by Weather Class", fontsize=13, fontweight="bold", pad=10)
    axes[1].set_xlabel("Weather Class", fontsize=11)
    axes[1].set_ylabel("Pressure (hPa)", fontsize=11)

    fig.suptitle("Meteorological Feature Distributions by Class", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(charts_dir / "eda_boxplots.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved EDA charts to: {charts_dir}")


def train_and_evaluate_gnb(
    df: pd.DataFrame, encoder: LabelEncoder, charts_dir: Path = CHARTS_DIR
) -> GaussianNB:
    """Train GaussianNB with 80/20 stratified split, evaluate, save confusion matrix & artifacts."""
    print("\n" + "=" * 70)
    print("STEP 2: MODEL 1 — GAUSSIAN NAIVE BAYES (GaussianNB)")
    print("=" * 70)

    X = df[FEATURE_COLUMNS]
    y = df["Weather_Encoded"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )

    model = GaussianNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    test_acc = accuracy_score(y_test, y_pred)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_scores = cross_val_score(GaussianNB(), X, y, cv=cv, scoring="accuracy")

    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(
        f"5-Fold Cross-Validation Accuracy: "
        f"{cv_scores.mean():.4f} +/- {cv_scores.std():.4f} "
        f"({cv_scores.mean() * 100:.2f}%)"
    )
    print("\nClassification Report:")
    print(
        classification_report(
            y_test, y_pred, target_names=encoder.classes_, digits=4
        )
    )

    # Save confusion matrix chart
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_,
        linewidths=0.8,
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("Gaussian Naive Bayes — Confusion Matrix", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("Actual Class", fontsize=11)
    fig.tight_layout()
    fig.savefig(charts_dir / "confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Persist model & encoder for Flask dashboard
    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    print(f"Saved Confusion Matrix to: {charts_dir / 'confusion_matrix.png'}")
    print(f"Saved model to {MODEL_PATH.name} and encoder to {ENCODER_PATH.name}")

    return model


def compute_explicit_bayes_rainy(
    df: pd.DataFrame, evidence_mask: pd.Series, scenario_name: str, evidence_desc: str
) -> dict[str, Any]:
    """
    Compute step-by-step Bayes' Theorem probabilities for P(Rainy | Evidence):
        P(Rainy | E) = [P(E | Rainy) * P(Rainy)] / P(E)
    """
    total_n = len(df)
    rainy_mask = df[TARGET_COLUMN] == "Rainy"

    count_rainy = int(rainy_mask.sum())
    count_not_rainy = total_n - count_rainy
    count_evidence = int(evidence_mask.sum())
    count_rainy_and_evidence = int((rainy_mask & evidence_mask).sum())
    count_not_rainy_and_evidence = int((~rainy_mask & evidence_mask).sum())

    prior_rainy = count_rainy / total_n
    prior_not_rainy = count_not_rainy / total_n
    likelihood_e_given_rainy = count_rainy_and_evidence / count_rainy if count_rainy else 0.0
    likelihood_e_given_not_rainy = (
        count_not_rainy_and_evidence / count_not_rainy if count_not_rainy else 0.0
    )
    evidence_prob = count_evidence / total_n
    posterior_rainy_given_e = (
        (likelihood_e_given_rainy * prior_rainy) / evidence_prob if evidence_prob > 0 else 0.0
    )

    print(f"\n--- {scenario_name}: E = [{evidence_desc}] ---")
    print(f"  Total observations (N)            : {total_n}")
    print(f"  Count(Rainy)                      : {count_rainy}")
    print(f"  Count(E)                          : {count_evidence}")
    print(f"  Count(Rainy AND E)                : {count_rainy_and_evidence}")
    print(f"  1. Prior      P(Rainy)            = {count_rainy}/{total_n} = {prior_rainy:.4f} ({prior_rainy * 100:.2f}%)")
    print(
        f"  2. Likelihood P(E | Rainy)        = {count_rainy_and_evidence}/{count_rainy} "
        f"= {likelihood_e_given_rainy:.4f} ({likelihood_e_given_rainy * 100:.2f}%)"
    )
    print(
        f"     [Complement P(E | Not Rainy)   = {count_not_rainy_and_evidence}/{count_not_rainy} "
        f"= {likelihood_e_given_not_rainy:.4f}]"
    )
    print(
        f"  3. Evidence   P(E)                = {count_evidence}/{total_n} "
        f"= {evidence_prob:.4f} ({evidence_prob * 100:.2f}%)"
    )
    print(
        f"  4. Posterior  P(Rainy | E)        = ({likelihood_e_given_rainy:.4f} * {prior_rainy:.4f}) / {evidence_prob:.4f} "
        f"= {posterior_rainy_given_e:.4f} ({posterior_rainy_given_e * 100:.2f}%)"
    )

    return {
        "scenario": scenario_name,
        "evidence": evidence_desc,
        "prior": prior_rainy,
        "likelihood": likelihood_e_given_rainy,
        "evidence_prob": evidence_prob,
        "posterior": posterior_rainy_given_e,
        "prior_not_rainy": prior_not_rainy,
    }


def run_explicit_bayes_module(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run explicit Bayes' Theorem analysis for Scenario A and Scenario B."""
    print("\n" + "=" * 70)
    print("STEP 3: MODEL 2 — EXPLICIT BAYES' THEOREM MODULE")
    print("=" * 70)
    print("Formula: P(Rainy | E) = [P(E | Rainy) * P(Rainy)] / P(E)")

    scenario_a = compute_explicit_bayes_rainy(
        df,
        evidence_mask=df["Humidity_Pct"] > 75.0,
        scenario_name="Scenario A",
        evidence_desc="Humidity > 75%",
    )

    scenario_b = compute_explicit_bayes_rainy(
        df,
        evidence_mask=(df["Humidity_Pct"] > 75.0) & (df["Pressure_hPa"] < 1013.0),
        scenario_name="Scenario B",
        evidence_desc="Humidity > 75% AND Pressure < 1013 hPa",
    )

    return [scenario_a, scenario_b]


def main() -> None:
    raw_base_df, source_msg = load_or_generate_dataset()
    print(f"Dataset source: {source_msg}")

    raw_with_anomalies = inject_raw_anomalies(raw_base_df)
    clean_df, encoder = preprocess_data(raw_with_anomalies)
    generate_eda_charts(clean_df)
    train_and_evaluate_gnb(clean_df, encoder)
    run_explicit_bayes_module(clean_df)

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE — All charts and model artifacts generated.")
    print("=" * 70)


if __name__ == "__main__":
    main()
