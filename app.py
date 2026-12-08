"""
Flask Web Dashboard for the Weather Prediction System.

Loads the trained Gaussian Naive Bayes model (`model.joblib`) and
LabelEncoder (`encoder.joblib`) produced by `weather_prediction.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

import weather_prediction

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
ENCODER_PATH = BASE_DIR / "encoder.joblib"
CHARTS_DIR = BASE_DIR / "static" / "charts"

PRESETS = {
    "sunny": {"temperature": 29.0, "humidity": 38.0, "wind_speed": 10.0, "pressure": 1021.0},
    "cloudy": {"temperature": 20.0, "humidity": 66.0, "wind_speed": 16.0, "pressure": 1013.0},
    "rainy": {"temperature": 14.0, "humidity": 89.0, "wind_speed": 25.0, "pressure": 1002.0},
}

FEATURE_COLUMNS = [
    "Temperature_C",
    "Humidity_Pct",
    "Wind_Speed_kmh",
    "Pressure_hPa",
]

CHART_SPECS = [
    {
        "filename": "eda_class_distribution.png",
        "title": "Weather Class Distribution",
        "caption": "Observation counts across Sunny, Cloudy, and Rainy classes after preprocessing.",
    },
    {
        "filename": "eda_correlation_heatmap.png",
        "title": "Feature Correlation Heatmap",
        "caption": "Pairwise Pearson correlation across temperature, humidity, wind speed, and pressure.",
    },
    {
        "filename": "eda_boxplots.png",
        "title": "Humidity & Pressure Boxplots",
        "caption": "Class-wise spread and medians for Humidity (%) and Atmospheric Pressure (hPa).",
    },
    {
        "filename": "confusion_matrix.png",
        "title": "GaussianNB Confusion Matrix",
        "caption": "80/20 stratified hold-out test evaluation of the Gaussian Naive Bayes classifier.",
    },
]

app = Flask(__name__)

_MODEL: Any = None
_ENCODER: Any = None


def ensure_artifacts() -> None:
    """Automatically run the Python ML/EDA pipeline if models or charts are missing."""
    missing_models = not MODEL_PATH.exists() or not ENCODER_PATH.exists()
    missing_charts = any(
        not (CHARTS_DIR / spec["filename"]).exists() for spec in CHART_SPECS
    )
    if missing_models or missing_charts:
        weather_prediction.main()


def load_model_artifacts() -> tuple[Any, Any]:
    """Load trained GaussianNB model and LabelEncoder from disk."""
    global _MODEL, _ENCODER
    if _MODEL is None or _ENCODER is None:
        ensure_artifacts()
        _MODEL = joblib.load(MODEL_PATH)
        _ENCODER = joblib.load(ENCODER_PATH)
    return _MODEL, _ENCODER


def get_alert_tier(rain_probability_pct: float) -> dict[str, str]:
    """Classify rain probability into a tiered Weather Alert Banner."""
    if rain_probability_pct > 80.0:
        return {
            "tier": "high",
            "label": "High-Priority Rain Alert",
            "detail": (
                f"Rain probability is {rain_probability_pct:.1f}% (> 80%). "
                "Significant precipitation is highly likely; advise weather precautions."
            ),
        }
    if rain_probability_pct >= 50.0:
        return {
            "tier": "advisory",
            "label": "Advisory Watch",
            "detail": (
                f"Rain probability is {rain_probability_pct:.1f}% (50%–80%). "
                "Moderate to elevated chance of rain; monitor conditions closely."
            ),
        }
    return {
        "tier": "normal",
        "label": "Normal / Clear",
        "detail": (
            f"Rain probability is {rain_probability_pct:.1f}% (< 50%). "
            "Low likelihood of rainfall under the current atmospheric readings."
        ),
    }


def get_available_charts() -> list[dict[str, str]]:
    """Return chart metadata for charts present in static/charts/."""
    charts: list[dict[str, str]] = []
    for spec in CHART_SPECS:
        chart_file = CHARTS_DIR / spec["filename"]
        if chart_file.exists():
            charts.append(
                {
                    "url": f"charts/{spec['filename']}",
                    "title": spec["title"],
                    "caption": spec["caption"],
                }
            )
    return charts


def parse_float(raw_value: str | None, default: float, min_val: float, max_val: float) -> float:
    """Safely parse and clamp a numeric form field."""
    if raw_value is None or raw_value.strip() == "":
        return default
    parsed = float(raw_value)
    if np.isnan(parsed) or np.isinf(parsed):
        raise ValueError("Invalid numeric input.")
    return max(min_val, min(max_val, parsed))


@app.route("/", methods=["GET", "POST"])
def index() -> str:
    ensure_artifacts()
    form_values = {
        "temperature": 22.0,
        "humidity": 64.0,
        "wind_speed": 15.0,
        "pressure": 1013.0,
    }
    prediction_result: dict[str, Any] | None = None
    error_message: str | None = None

    if request.method == "POST":
        try:
            preset_key = request.form.get("preset", "").strip().lower()
            if preset_key in PRESETS:
                form_values = dict(PRESETS[preset_key])
            else:
                form_values["temperature"] = parse_float(
                    request.form.get("temperature"), 22.0, -20.0, 55.0
                )
                form_values["humidity"] = parse_float(
                    request.form.get("humidity"), 64.0, 0.0, 100.0
                )
                form_values["wind_speed"] = parse_float(
                    request.form.get("wind_speed"), 15.0, 0.0, 120.0
                )
                form_values["pressure"] = parse_float(
                    request.form.get("pressure"), 1013.0, 950.0, 1050.0
                )

            model, encoder = load_model_artifacts()
            features_df = pd.DataFrame(
                [
                    [
                        form_values["temperature"],
                        form_values["humidity"],
                        form_values["wind_speed"],
                        form_values["pressure"],
                    ]
                ],
                columns=FEATURE_COLUMNS,
            )

            probabilities = model.predict_proba(features_df)[0]
            class_names = [str(c) for c in encoder.classes_]
            prob_by_class = {
                cls_name: float(prob) * 100.0
                for cls_name, prob in zip(class_names, probabilities)
            }

            predicted_idx = int(np.argmax(probabilities))
            predicted_class = class_names[predicted_idx]

            # Order display consistently: Sunny, Cloudy, Rainy
            preferred_order = ["Sunny", "Cloudy", "Rainy"]
            ordered_classes = [c for c in preferred_order if c in prob_by_class] + [
                c for c in class_names if c not in preferred_order
            ]
            probability_bars = [
                {
                    "label": cls_name,
                    "pct": round(prob_by_class[cls_name], 1),
                    "key": cls_name.lower(),
                }
                for cls_name in ordered_classes
            ]

            rain_prob = prob_by_class.get("Rainy", 0.0)
            alert = get_alert_tier(rain_prob)

            prediction_result = {
                "predicted_class": predicted_class,
                "predicted_key": predicted_class.lower(),
                "confidence_pct": round(prob_by_class[predicted_class], 1),
                "rain_probability_pct": round(rain_prob, 1),
                "probability_bars": probability_bars,
                "alert": alert,
            }
        except (ValueError, FileNotFoundError) as exc:
            error_message = str(exc)

    return render_template(
        "index.html",
        form_values=form_values,
        prediction=prediction_result,
        error_message=error_message,
        charts=get_available_charts(),
    )


if __name__ == "__main__":
    ensure_artifacts()
    app.run(host="127.0.0.1", port=5000, debug=False)
