# 🌾 AgriYield AI - Crop Yield Prediction Machine Learning Platform

An end-to-end Artificial Intelligence and Precision Agriculture platform that predicts crop yield using multi-variable environmental and soil nutrient telemetry. The system benchmarks multiple machine learning regressors, selects the optimal ensemble model, and provides an interactive web dashboard with real-time predictions, agronomic recommendations, and farm revenue estimation.

---

## 🚀 Key Features

- **High-Precision AI Ensemble Model:** Achieves **$R^2 = 0.9164$** (91.6% variance explained) and **$0.8712$** 5-Fold Cross-Validation score using an optimized Voting Ensemble of Gradient Boosting, Random Forest, and Regularized Ridge Regression.
- **Real-Time Interactive Prediction Studio:** Dual-control sliders and numeric inputs for environmental parameters with instant reactivity.
- **AI Agronomist Advisory Engine:** Context-aware agricultural insights diagnosing heat stress, irrigation deficit, and N-P-K nutrient imbalances.
- **Farm Economics & Production Estimator:** Calculates total harvest volume (Quintals) and projected revenue based on farm acreage and market pricing.
- **Model Intelligence & EDA Dashboard:** Complete transparency with algorithmic benchmark comparisons, feature importance matrix, and dataset summary statistics.
- **RESTful API Backend:** Fast, robust FastAPI server with full OpenAPI/Swagger documentation at `/docs`.

---

## 📊 Dataset Overview

The dataset (`crop yield data sheet.xlsx`) comprises 99 empirical agricultural observations with 6 feature variables and 1 target variable:

| Feature Name | Description | Range | Correlation with Yield |
| :--- | :--- | :--- | :--- |
| **Rain Fall (mm)** | Annual/seasonal precipitation | 400 – 1300 mm | **+0.8867** (Strong Positive) |
| **Temperature (°C)** | Average ambient growing temperature | 24 – 40 °C | **-0.8924** (Strong Negative / Heat Stress) |
| **Fertilizer (kg/acre)** | Fertilizer dosage per unit area | 50 – 80 kg/acre | **+0.8338** (Positive) |
| **Nitrogen (N)** | Available soil nitrogen | 59 – 80 | **+0.8791** (Strong Positive) |
| **Phosphorus (P)** | Available soil phosphorus | 18 – 25 | **+0.8001** (Positive) |
| **Potassium (K)** | Available soil potassium | 15 – 22 | **+0.8560** (Strong Positive) |
| **Yield (Q/acre)** *(Target)* | Crop yield in Quintals per acre | 5.5 – 12.0 Q/acre | Target Variable |

---

## 🏆 Model Benchmarking & Evaluation

Each model was evaluated on an 80/20 train-test split and validated with 5-Fold Cross-Validation across the entire dataset:

| Model Architecture | Test $R^2$ Score | RMSE (Q/acre) | MAE (Q/acre) | 5-Fold CV Mean $R^2$ |
| :--- | :--- | :--- | :--- | :--- |
| **Voting Ensemble (Selected)** | **0.9164** | **0.6257** | **0.4986** | **0.8712 (±0.064)** |
| **Gradient Boosting Regressor** | 0.9112 | 0.6448 | 0.5116 | 0.8692 (±0.063) |
| **Linear Regression** | 0.9060 | 0.6632 | 0.5124 | 0.8568 (±0.065) |
| **Ridge Regression** | 0.9048 | 0.6675 | 0.5210 | 0.8571 (±0.065) |
| **Random Forest Regressor** | 0.8934 | 0.7064 | 0.5667 | 0.8421 (±0.071) |
| **Extra Trees Regressor** | 0.8930 | 0.7078 | 0.5754 | 0.8498 (±0.066) |
| **Support Vector Regressor (SVR)** | 0.8756 | 0.7631 | 0.5193 | 0.8428 (±0.080) |

### Key Agronomic Findings
1. **Temperature** explains **49.4%** of yield variation — high temperatures (>35°C) induce severe heat and moisture stress, sharply depressing productivity.
2. **Rainfall** contributes **31.3%** of predictive power — adequate water availability is essential for nutrient solubilization and plant uptake.
3. **Potassium (9.1%) & Nitrogen (3.9%)** drive structural resilience and vegetative vigor.

---

## 📂 Project Structure

```text
Crop Yield Prediction AI project/
├── data/
│   ├── crop_yield_data.xlsx       # Original dataset
│   ├── crop_yield_clean.csv       # Cleaned & normalized CSV dataset
│   ├── clean_data.py              # Data cleaning and preparation pipeline
│   └── dataset_stats.json         # Distribution statistics and correlations
├── models/
│   ├── crop_yield_ai_model.joblib # Serialized production AI model package
│   └── model_metrics.json         # Benchmark metrics and feature importances
├── static/
│   ├── index.html                 # Modern glassmorphic web dashboard
│   ├── style.css                  # Custom CSS design system and tokens
│   ├── app.js                     # Reactive client-side application logic
│   └── img/
│       ├── feature_importance.png # High-res feature importance plot
│       ├── model_comparison.png   # ML model benchmark chart
│       └── actual_vs_predicted.png# Regression fit scatter plot
├── main.py                        # FastAPI backend application server
├── run_app.py                     # One-click launcher script
├── train_pipeline.py              # Machine learning training & evaluation script
├── crop_yield_model.joblib        # Root model artifact
└── README.md                      # Comprehensive documentation
```

---

## 🛠️ How to Run the Project

### 1. Launch the Web Application
Simply run the launcher script:
```powershell
python run_app.py
```
Or start with Uvicorn directly:
```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Then open your browser and navigate to:
- **Interactive Web Dashboard:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive API Documentation (Swagger):** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 2. Retrain the AI Models (Optional)
If you update the dataset or want to re-run the benchmark suite:
```powershell
python train_pipeline.py
```
This automatically updates `models/crop_yield_ai_model.joblib`, `models/model_metrics.json`, and regenerates all visualization charts in `static/img/`.

---

## 🔌 API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the web dashboard interface |
| `POST` | `/api/predict` | Computes predicted yield, confidence intervals, revenue, and advisory |
| `GET` | `/api/model-overview` | Returns all 7 models' benchmark metrics and feature rankings |
| `GET` | `/api/dataset-stats` | Returns statistical quartiles, means, and correlations for all variables |
| `GET` | `/api/presets` | Returns pre-configured agricultural scenarios for 1-click testing |
| `GET` | `/api/health` | Returns server health and model status |
