"""
Crop Yield Prediction - Data Cleaning and Preprocessing Pipeline
Reads the raw crop yield Excel sheet, fixes formatting/typos, drops empty rows,
and exports clean CSV and dataset statistics.
"""

import os
import json
import pandas as pd
import numpy as np

def clean_and_prepare_data(raw_path="data/crop_yield_data.xlsx", output_csv="data/crop_yield_clean.csv", stats_json="data/dataset_stats.json"):
    print(f"Loading raw dataset from {raw_path}...")
    df_raw = pd.read_excel(raw_path)
    
    # Drop rows that are completely or mostly NaN (the last 10 blank rows)
    df = df_raw.dropna(subset=['Rain Fall (mm)', 'Fertilizer']).copy()
    
    # Rename columns to standardized, clean English names
    column_mapping = {
        'Rain Fall (mm)': 'rainfall_mm',
        'Fertilizer': 'fertilizer_kg',
        'Temperatue': 'temperature_c',
        'Nitrogen (N)': 'nitrogen_n',
        'Phosphorus (P)': 'phosphorus_p',
        'Potassium (K)': 'potassium_k',
        'Yeild (Q/acre)': 'yield_q_acre'
    }
    df.rename(columns=column_mapping, inplace=True)
    
    # Clean temperature (convert to numeric, handle any stray characters like ':')
    df['temperature_c'] = pd.to_numeric(df['temperature_c'], errors='coerce')
    
    # Drop any remaining null rows if any
    df.dropna(inplace=True)
    
    # Reset index
    df.reset_index(drop=True, inplace=True)
    
    # Ensure all columns are float
    for col in df.columns:
        df[col] = df[col].astype(float)
        
    print(f"Cleaned dataset shape: {df.shape} (rows: {len(df)}, columns: {len(df.columns)})")
    
    # Save clean CSV
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Clean data saved to {output_csv}")
    
    # Generate comprehensive summary statistics
    stats = {}
    for col in df.columns:
        s = df[col]
        stats[col] = {
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
            "mean": round(float(s.mean()), 2),
            "median": round(float(s.median()), 2),
            "std": round(float(s.std()), 2),
            "q25": round(float(s.quantile(0.25)), 2),
            "q75": round(float(s.quantile(0.75)), 2)
        }
        
    # Correlations with yield
    corr = df.corr()['yield_q_acre'].to_dict()
    corr_rounded = {k: round(float(v), 4) for k, v in corr.items()}
    
    dataset_metadata = {
        "total_samples": len(df),
        "features": [c for c in df.columns if c != 'yield_q_acre'],
        "target": 'yield_q_acre',
        "feature_labels": {
            "rainfall_mm": "Rainfall (mm)",
            "fertilizer_kg": "Fertilizer (kg/acre)",
            "temperature_c": "Temperature (°C)",
            "nitrogen_n": "Nitrogen (N)",
            "phosphorus_p": "Phosphorus (P)",
            "potassium_k": "Potassium (K)",
            "yield_q_acre": "Yield (Quintals/acre)"
        },
        "stats": stats,
        "correlations": corr_rounded
    }
    
    with open(stats_json, "w") as f:
        json.dump(dataset_metadata, f, indent=2)
        
    print(f"Dataset statistics exported to {stats_json}")
    return df, dataset_metadata

if __name__ == "__main__":
    clean_and_prepare_data()
