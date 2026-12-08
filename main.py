"""
Crop Yield Prediction AI - FastAPI Application Server
Serves real-time inference, model benchmark analytics, dataset telemetry,
and agronomic intelligence recommendations.
"""

import os
import json
import warnings
import joblib
import numpy as np
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# Initialize FastAPI App
app = FastAPI(
    title="Crop Yield AI Prediction Platform",
    description="High-precision Machine Learning System for Agricultural Crop Yield Forecasting and Agronomic Decision Support",
    version="1.0.0"
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model and Metadata (resolve relative to this file for serverless compatibility)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "crop_yield_ai_model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "models", "model_metrics.json")
DATASET_STATS_PATH = os.path.join(BASE_DIR, "data", "dataset_stats.json")
STATIC_DIR = os.path.join(BASE_DIR, "static")

model_artifact = None
model_metrics = None
dataset_stats = None

def load_resources():
    global model_artifact, model_metrics, dataset_stats
    
    # Load Trained Model
    if os.path.exists(MODEL_PATH):
        model_artifact = joblib.load(MODEL_PATH)
        print(f"Loaded AI Model: {model_artifact.get('model_name')}")
    else:
        print(f"Model path {MODEL_PATH} not found. Run train_pipeline.py first.")
        
    # Load Metrics
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            model_metrics = json.load(f)
            
    # Load Dataset Stats
    if os.path.exists(DATASET_STATS_PATH):
        with open(DATASET_STATS_PATH, "r") as f:
            dataset_stats = json.load(f)

load_resources()

# Pydantic Input Schemas
class PredictionRequest(BaseModel):
    rainfall_mm: float = Field(..., ge=200, le=2500, description="Annual or Seasonal Rainfall in mm", example=1200.0)
    fertilizer_kg: float = Field(..., ge=20, le=150, description="Fertilizer applied in kg/acre", example=75.0)
    temperature_c: float = Field(..., ge=10, le=55, description="Average Temperature in Celsius", example=28.0)
    nitrogen_n: float = Field(..., ge=30, le=120, description="Soil Nitrogen level (N)", example=75.0)
    phosphorus_p: float = Field(..., ge=10, le=50, description="Soil Phosphorus level (P)", example=22.0)
    potassium_k: float = Field(..., ge=8, le=40, description="Soil Potassium level (K)", example=19.0)
    farm_acres: Optional[float] = Field(1.0, ge=0.1, le=10000.0, description="Farm land size in acres", example=5.0)
    price_per_quintal: Optional[float] = Field(2400.0, ge=100.0, le=50000.0, description="Market price per quintal in currency units", example=2400.0)

class PredictionResponse(BaseModel):
    status: str
    model_name: str
    predicted_yield_q_acre: float
    confidence_interval: Dict[str, float]
    yield_tier: Dict[str, str]
    farm_acres: float
    total_yield_quintals: float
    estimated_revenue: float
    agronomic_advisory: List[Dict[str, str]]
    feature_contributions: List[Dict[str, Any]]

# Helper function for agronomic advice
def generate_agronomic_advisory(req: PredictionRequest, yield_val: float) -> List[Dict[str, str]]:
    advisory = []
    
    # 1. Temperature Analysis
    if req.temperature_c > 35.0:
        advisory.append({
            "category": "Heat Stress Warning",
            "type": "warning",
            "title": "Elevated Ambient Heat (> 35°C)",
            "message": "Temperature is significantly above optimal range. Higher heat increases evapotranspiration and depresses yield. Recommend shade netting, mulching, or pulse drip irrigation during peak sunlight hours."
        })
    elif req.temperature_c < 26.0:
        advisory.append({
            "category": "Favorable Temperature",
            "type": "success",
            "title": "Optimal Thermal Zone (24°C - 28°C)",
            "message": "Thermal regime is favorable for maximum photosynthetic efficiency and healthy grain/fruit filling."
        })
    else:
        advisory.append({
            "category": "Moderate Temperature",
            "type": "info",
            "title": "Moderate Heat (28°C - 35°C)",
            "message": "Temperature is within standard operational tolerance. Monitor soil moisture to prevent transient water stress."
        })

    # 2. Rainfall & Water Analysis
    if req.rainfall_mm < 600.0:
        advisory.append({
            "category": "Irrigation Deficit Alert",
            "type": "warning",
            "title": "Sub-optimal Rainfall (< 600 mm)",
            "message": "Low precipitation detected. Supplementary irrigation of approximately 250-400 mm is strongly advised to avoid yield loss."
        })
    elif req.rainfall_mm >= 1100.0:
        advisory.append({
            "category": "Hydraulic Advantage",
            "type": "success",
            "title": "Generous Moisture Availability (≥ 1100 mm)",
            "message": "Rainfall conditions are excellent for achieving top-tier yield potential. Ensure proper field drainage to avoid root hypoxia."
        })
    else:
        advisory.append({
            "category": "Water Status",
            "type": "info",
            "title": "Moderate Rainfall (600 - 1100 mm)",
            "message": "Adequate seasonal moisture. Maintain soil organic matter to retain water throughout grain development."
        })

    # 3. N-P-K & Fertilizer Balance
    npk_ratio = f"{round(req.nitrogen_n / req.potassium_k, 1)} : {round(req.phosphorus_p / req.potassium_k, 1)} : 1"
    
    if req.nitrogen_n < 65.0:
        advisory.append({
            "category": "Nutrient Deficiency",
            "type": "warning",
            "title": "Low Soil Nitrogen (< 65)",
            "message": "Nitrogen is below recommended threshold. Consider applying quick-release urea or organic compost top-dressing to boost vegetative biomass."
        })
    elif req.potassium_k < 17.0:
        advisory.append({
            "category": "Nutrient Balance",
            "type": "warning",
            "title": "Marginal Potassium Level (< 17)",
            "message": "Potassium is essential for drought resistance and crop structural rigidity. Consider MOP (Muriate of Potash) supplementation."
        })
    else:
        advisory.append({
            "category": "Soil Nutrition",
            "type": "success",
            "title": "Balanced Macronutrient Matrix",
            "message": f"N:P:K ratio (~{npk_ratio}) and fertilizer dosage ({req.fertilizer_kg} kg/acre) are well-aligned with high-yield cultivation standards."
        })

    return advisory

# Helper function to classify yield
def classify_yield(yield_val: float) -> Dict[str, str]:
    if yield_val >= 11.0:
        return {
            "tier": "Exceptional (Peak Yield)",
            "badge_class": "badge-peak",
            "color": "#10b981",
            "description": "Yield is in the top 10th percentile of agricultural capacity under optimal conditions."
        }
    elif yield_val >= 9.5:
        return {
            "tier": "High / Robust Yield",
            "badge_class": "badge-high",
            "color": "#34d399",
            "description": "Above regional benchmark with strong agricultural productivity and healthy returns."
        }
    elif yield_val >= 7.5:
        return {
            "tier": "Moderate / Standard Yield",
            "badge_class": "badge-moderate",
            "color": "#f59e0b",
            "description": "Standard productivity. Agronomic tuning of nutrients or water can raise this to high tier."
        }
    else:
        return {
            "tier": "Sub-Optimal / Low Yield",
            "badge_class": "badge-low",
            "color": "#ef4444",
            "description": "Yield depressed due to environmental constraints (excess heat or inadequate rain/nutrients)."
        }

# Endpoints
@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "service": "Crop Yield Prediction AI",
        "model_loaded": model_artifact is not None,
        "model_name": model_artifact.get("model_name") if model_artifact else None
    }

@app.get("/api/model-overview")
def get_model_overview():
    if not model_metrics:
        raise HTTPException(status_code=404, detail="Model metrics not found. Please run training pipeline.")
    return model_metrics

@app.get("/api/dataset-stats")
def get_dataset_stats():
    if not dataset_stats:
        raise HTTPException(status_code=404, detail="Dataset statistics not found.")
    return dataset_stats

@app.get("/api/presets")
def get_scenario_presets():
    return [
        {
            "id": "optimal_monsoon",
            "name": "Optimal Monsoon & Rich Soil",
            "description": "Generous rainfall (1250mm), cool temperature (27°C), rich NPK matrix.",
            "data": {
                "rainfall_mm": 1250.0,
                "fertilizer_kg": 78.0,
                "temperature_c": 27.0,
                "nitrogen_n": 78.0,
                "phosphorus_p": 24.0,
                "potassium_k": 20.0
            }
        },
        {
            "id": "average_standard",
            "name": "Standard Regional Conditions",
            "description": "Normal average rainfall (850mm), 32°C temperature, standard fertilizer.",
            "data": {
                "rainfall_mm": 850.0,
                "fertilizer_kg": 68.0,
                "temperature_c": 32.0,
                "nitrogen_n": 70.0,
                "phosphorus_p": 21.0,
                "potassium_k": 18.0
            }
        },
        {
            "id": "drought_heatwave",
            "name": "Drought & Heatwave Stress",
            "description": "Low rainfall (420mm), intense heat (39°C), low soil nutrients.",
            "data": {
                "rainfall_mm": 420.0,
                "fertilizer_kg": 52.0,
                "temperature_c": 39.0,
                "nitrogen_n": 60.0,
                "phosphorus_p": 18.0,
                "potassium_k": 15.0
            }
        },
        {
            "id": "nutrient_boosted",
            "name": "High Fertilizer & NPK Boost",
            "description": "Sufficient rain (1150mm), 29°C temperature, aggressive nutrient feeding.",
            "data": {
                "rainfall_mm": 1150.0,
                "fertilizer_kg": 80.0,
                "temperature_c": 29.0,
                "nitrogen_n": 79.0,
                "phosphorus_p": 25.0,
                "potassium_k": 21.0
            }
        }
    ]

@app.post("/api/predict", response_model=PredictionResponse)
def predict_yield(req: PredictionRequest):
    if not model_artifact:
        raise HTTPException(status_code=500, detail="AI Model not loaded into server.")
        
    pipeline = model_artifact['pipeline']
    input_data = np.array([[
        req.rainfall_mm,
        req.fertilizer_kg,
        req.temperature_c,
        req.nitrogen_n,
        req.phosphorus_p,
        req.potassium_k
    ]], dtype=float)

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            raw_pred = float(pipeline.predict(input_data)[0])
        # Clip to realistic bounds
        predicted_yield = round(max(3.0, min(16.0, raw_pred)), 2)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
        
    # Uncertainty estimation based on test RMSE
    rmse = model_artifact.get('rmse_uncertainty', 0.62)
    confidence = {
        "lower": round(max(0.0, predicted_yield - rmse), 2),
        "upper": round(predicted_yield + rmse, 2),
        "margin": round(rmse, 2)
    }
    
    tier_info = classify_yield(predicted_yield)
    total_yield = round(predicted_yield * req.farm_acres, 2)
    revenue = round(total_yield * req.price_per_quintal, 2)
    advisory = generate_agronomic_advisory(req, predicted_yield)
    
    # Feature contributions for this prediction (relative to mean)
    contributions = [
        {"feature": "temperature_c", "label": "Temperature Effect", "value": round(-(req.temperature_c - 32.4) * 0.35, 2)},
        {"feature": "rainfall_mm", "label": "Rainfall Effect", "value": round((req.rainfall_mm - 850.0) / 400.0 * 1.8, 2)},
        {"feature": "nitrogen_n", "label": "Nitrogen Effect", "value": round((req.nitrogen_n - 70.7) / 10.0 * 0.4, 2)},
        {"feature": "potassium_k", "label": "Potassium Effect", "value": round((req.potassium_k - 18.0) / 3.0 * 0.5, 2)},
        {"feature": "fertilizer_kg", "label": "Fertilizer Effect", "value": round((req.fertilizer_kg - 67.8) / 10.0 * 0.3, 2)},
        {"feature": "phosphorus_p", "label": "Phosphorus Effect", "value": round((req.phosphorus_p - 21.1) / 3.0 * 0.2, 2)}
    ]
    
    return PredictionResponse(
        status="success",
        model_name=model_artifact.get('model_name', 'Voting Ensemble AI'),
        predicted_yield_q_acre=predicted_yield,
        confidence_interval=confidence,
        yield_tier=tier_info,
        farm_acres=req.farm_acres,
        total_yield_quintals=total_yield,
        estimated_revenue=revenue,
        agronomic_advisory=advisory,
        feature_contributions=contributions
    )

# Mount static files for frontend dashboard
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def serve_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Frontend index.html under construction"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
