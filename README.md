# Weather Prediction System

An end-to-end Python AI & Data Science mini-project that combines **Gaussian Naive Bayes (`GaussianNB`)** and **Explicit Bayes' Theorem** to classify weather conditions (`Sunny`, `Cloudy`, `Rainy`), explain rain likelihood mathematically, and serve live predictions through an interactive Flask dashboard.

## Project Structure

```text
.
├── weather_prediction.py      # Data generation/loading, preprocessing, EDA, ML & Bayes' Theorem pipeline
├── app.py                     # Interactive Flask web dashboard
├── templates/
│   └── index.html             # Responsive HTML5 + CSS3 UI
├── static/
│   └── charts/                # Generated high-DPI EDA & Confusion Matrix PNGs
├── model.joblib               # Trained GaussianNB classifier (generated)
├── encoder.joblib             # Fitted LabelEncoder (generated)
├── requirements.txt           # Python package dependencies
└── README.md                  # Project documentation
```

## Features

1. **Data & Preprocessing (`weather_prediction.py`)**
   - Generates a reproducible 500-row meteorological dataset (`seed=42`) with `Temperature_C`, `Humidity_Pct`, `Wind_Speed_kmh`, `Pressure_hPa`, and `Weather` (`Sunny`, `Cloudy`, `Rainy`).
   - Optionally loads a `seattle-weather.csv` drop-in file placed in the project root.
   - Injects 4 missing values and 2 extreme temperature outliers to demonstrate median imputation, IQR-based outlier removal on `Temperature_C`, and `LabelEncoder` target encoding.

2. **Exploratory Data Analysis (200 DPI PNGs in `static/charts/`)**
   - `eda_class_distribution.png` — Weather class countplot with bar value labels.
   - `eda_correlation_heatmap.png` — Pearson correlation heatmap of the 4 numerical features.
   - `eda_boxplots.png` — Side-by-side boxplots of `Humidity_Pct` and `Pressure_hPa` by weather class.

3. **Two AI / Probabilistic Concepts**
   - **Model 1 — Gaussian Naive Bayes (`GaussianNB`)**: 80/20 stratified split, test accuracy, 5-fold cross-validation mean/std, full classification report, confusion matrix (`static/charts/confusion_matrix.png`), and `joblib` artifact export.
   - **Model 2 — Explicit Bayes' Theorem**: Computes step-by-step Prior $P(\text{Rainy})$, Likelihood $P(E \mid \text{Rainy})$, Evidence $P(E)$, and Posterior $P(\text{Rainy} \mid E)$ for:
     - **Scenario A**: `Humidity > 75%`
     - **Scenario B**: `Humidity > 75% AND Pressure < 1013 hPa`

4. **Interactive Flask Dashboard (`app.py` + `templates/index.html`)**
   - Synchronized sliders and number inputs for temperature, humidity, wind speed, and atmospheric pressure, plus quick scenario presets.
   - Displays the predicted weather class, class-wise posterior probability progress bars, and a tiered Weather Alert Banner:
     - **Normal / Clear** (`< 50%` rain probability)
     - **Advisory Watch** (`50%–80%` rain probability)
     - **High-Priority Rain Alert** (`> 80%` rain probability)
   - Displays the saved EDA and Confusion Matrix charts below the prediction panel.

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the ML & EDA Pipeline (Optional Standalone Step)
```bash
python weather_prediction.py
```
This prints preprocessing diagnostics, model metrics, and explicit Bayes' Theorem breakdowns, and generates `model.joblib`, `encoder.joblib`, and all charts in `static/charts/`.

### 3. Launch the Flask Dashboard
```bash
python app.py
```
If `model.joblib`, `encoder.joblib`, or any chart in `static/charts/` is missing, `app.py` automatically runs `weather_prediction.py` first so the entire project can be created and launched using Python alone.

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.
