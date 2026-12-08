"""
Crop Yield AI Model Training & Evaluation Pipeline
Trains multiple state-of-the-art regressors, performs 5-fold cross-validation,
extracts feature importances, evaluates metrics, and exports the production model artifact.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    ExtraTreesRegressor,
    VotingRegressor
)
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

def train_and_evaluate():
    # 1. Load data
    data_path = "data/crop_yield_clean.csv"
    if not os.path.exists(data_path):
        from data.clean_data import clean_and_prepare_data
        clean_and_prepare_data()
        
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} records from {data_path}")
    
    feature_cols = ['rainfall_mm', 'fertilizer_kg', 'temperature_c', 'nitrogen_n', 'phosphorus_p', 'potassium_k']
    feature_labels = {
        'rainfall_mm': 'Rain Fall (mm)',
        'fertilizer_kg': 'Fertilizer (kg/acre)',
        'temperature_c': 'Temperature (°C)',
        'nitrogen_n': 'Nitrogen (N)',
        'phosphorus_p': 'Phosphorus (P)',
        'potassium_k': 'Potassium (K)'
    }
    target_col = 'yield_q_acre'
    
    X = df[feature_cols]
    y = df[target_col]
    
    # 2. Split into Train & Test (80% / 20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    print(f"Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")
    
    # 3. Define candidate model pipelines
    models_dict = {
        'Gradient Boosting': Pipeline([
            ('regressor', GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.08, random_state=42))
        ]),
        'Random Forest': Pipeline([
            ('regressor', RandomForestRegressor(n_estimators=120, max_depth=6, random_state=42))
        ]),
        'Extra Trees': Pipeline([
            ('regressor', ExtraTreesRegressor(n_estimators=120, max_depth=6, random_state=42))
        ]),
        'Voting Ensemble': Pipeline([
            ('regressor', VotingRegressor([
                ('gb', GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.08, random_state=42)),
                ('rf', RandomForestRegressor(n_estimators=120, max_depth=6, random_state=42)),
                ('ridge', Pipeline([('scaler', StandardScaler()), ('reg', Ridge(alpha=1.5))]))
            ]))
        ]),
        'Ridge Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', Ridge(alpha=1.5))
        ]),
        'Linear Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', LinearRegression())
        ]),
        'Support Vector Regressor': Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', SVR(C=10.0, epsilon=0.1))
        ])
    }
    
    results = {}
    fitted_models = {}
    test_predictions = {}
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    print("\n" + "="*70)
    print(f"{'Model Name':<26} | {'Test R²':<8} | {'RMSE':<8} | {'MAE':<8} | {'5-Fold CV R²':<12}")
    print("="*70)
    
    for name, pipeline in models_dict.items():
        # Fit model on training split
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        
        test_r2 = float(r2_score(y_test, y_pred))
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        test_mae = float(mean_absolute_error(y_test, y_pred))
        test_mape = float(mean_absolute_percentage_error(y_test, y_pred) * 100)
        
        # 5-fold cross validation across full dataset for stability benchmark
        cv_scores = cross_val_score(pipeline, X, y, cv=kf, scoring='r2')
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())
        
        results[name] = {
            'r2': round(test_r2, 4),
            'rmse': round(test_rmse, 4),
            'mae': round(test_mae, 4),
            'mape': round(test_mape, 2),
            'cv_r2_mean': round(cv_mean, 4),
            'cv_r2_std': round(cv_std, 4)
        }
        fitted_models[name] = pipeline
        test_predictions[name] = [round(float(v), 2) for v in y_pred]
        
        print(f"{name:<26} | {test_r2:<8.4f} | {test_rmse:<8.4f} | {test_mae:<8.4f} | {cv_mean:.4f} (±{cv_std:.4f})")
        
    print("="*70)
    
    # Identify best model based on CV R2 + Test R2
    best_model_name = max(results.keys(), key=lambda k: (results[k]['cv_r2_mean'] + results[k]['r2']))
    best_pipeline = fitted_models[best_model_name]
    print(f"\nWinning Model Selected: {best_model_name} (Test R²: {results[best_model_name]['r2']}, CV R²: {results[best_model_name]['cv_r2_mean']})")
    
    # 4. Feature importances extraction (using Gradient Boosting & Random Forest)
    gbr_model = fitted_models['Gradient Boosting'].named_steps['regressor']
    rf_model = fitted_models['Random Forest'].named_steps['regressor']
    
    gbr_importances = {col: round(float(imp) * 100, 2) for col, imp in zip(feature_cols, gbr_model.feature_importances_)}
    rf_importances = {col: round(float(imp) * 100, 2) for col, imp in zip(feature_cols, rf_model.feature_importances_)}
    
    # Blended importance for display
    blended_importances = {
        col: round(0.6 * gbr_importances[col] + 0.4 * rf_importances[col], 2)
        for col in feature_cols
    }
    sorted_importances = sorted(
        [{'feature': k, 'label': feature_labels[k], 'importance': v} for k, v in blended_importances.items()],
        key=lambda x: x['importance'],
        reverse=True
    )
    
    # 5. Fit the best pipeline on full dataset for production inference
    prod_pipeline = models_dict[best_model_name]
    prod_pipeline.fit(X, y)
    
    # 6. Save model artifact
    os.makedirs("models", exist_ok=True)
    model_save_path = "models/crop_yield_ai_model.joblib"
    
    model_package = {
        'pipeline': prod_pipeline,
        'model_name': best_model_name,
        'feature_names': feature_cols,
        'feature_labels': feature_labels,
        'target_name': target_col,
        'test_metrics': results[best_model_name],
        'rmse_uncertainty': results[best_model_name]['rmse']
    }
    joblib.dump(model_package, model_save_path)
    print(f"Production model package exported to {model_save_path}")
    
    # Also overwrite the root crop_yield_model.joblib for compatibility
    joblib.dump(model_package, "crop_yield_model.joblib")
    
    # 7. Save metrics JSON
    metrics_data = {
        'best_model': best_model_name,
        'best_metrics': results[best_model_name],
        'all_models': results,
        'feature_importances': sorted_importances,
        'test_actuals': [round(float(v), 2) for v in y_test.values],
        'test_predictions': test_predictions[best_model_name],
        'dataset_sample_count': len(df)
    }
    with open("models/model_metrics.json", "w") as f:
        json.dump(metrics_data, f, indent=2)
    print("Metrics JSON saved to models/model_metrics.json")
    
    # 8. Generate Visual Charts
    generate_evaluation_charts(results, sorted_importances, y_test.values, test_predictions[best_model_name], best_model_name)
    
    return metrics_data

def generate_evaluation_charts(results, importances, y_actual, y_predicted, best_model_name):
    # Set modern dark styling for charts
    plt.style.use('dark_background')
    
    # Chart 1: Feature Importances
    plt.figure(figsize=(9, 5), facecolor='#0d1b14')
    ax = plt.gca()
    ax.set_facecolor('#0d1b14')
    
    labels = [item['label'] for item in importances][::-1]
    values = [item['importance'] for item in importances][::-1]
    
    bars = ax.barh(labels, values, color='#10b981', edgecolor='#34d399', height=0.55)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1.0, bar.get_y() + bar.get_height()/2, f'{w:.1f}%', va='center', ha='left', color='#e2e8f0', fontweight='bold', fontsize=11)
        
    ax.set_xlim(0, max(values) + 12)
    ax.set_xlabel('Predictive Influence (%)', color='#94a3b8', fontsize=12, labelpad=10)
    ax.set_title('AI Crop Yield Feature Importance Matrix', color='#f8fafc', fontsize=14, fontweight='bold', pad=15)
    ax.tick_params(colors='#cbd5e1', labelsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#1e293b')
    ax.spines['bottom'].set_color('#1e293b')
    plt.tight_layout()
    plt.savefig('static/img/feature_importance.png', dpi=200, facecolor='#0d1b14')
    plt.close()
    
    # Chart 2: Model Comparison (R2 Scores)
    plt.figure(figsize=(10, 5), facecolor='#0d1b14')
    ax = plt.gca()
    ax.set_facecolor('#0d1b14')
    
    models = list(results.keys())
    r2_scores = [results[m]['r2'] for m in models]
    colors = ['#10b981' if m == best_model_name else '#3b82f6' for m in models]
    
    bars = ax.bar(models, r2_scores, color=colors, edgecolor='#64748b', width=0.5)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f'{h:.3f}', ha='center', va='bottom', color='#f1f5f9', fontweight='bold', fontsize=10)
        
    ax.set_ylim(0.7, 1.0)
    ax.set_ylabel('Test R² Score', color='#94a3b8', fontsize=12)
    ax.set_title('Benchmarking ML Models on Crop Yield Prediction', color='#f8fafc', fontsize=14, fontweight='bold', pad=15)
    plt.xticks(rotation=20, ha='right', color='#cbd5e1', fontsize=10)
    ax.tick_params(colors='#cbd5e1')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#1e293b')
    ax.spines['bottom'].set_color('#1e293b')
    plt.tight_layout()
    plt.savefig('static/img/model_comparison.png', dpi=200, facecolor='#0d1b14')
    plt.close()
    
    # Chart 3: Predicted vs Actual
    plt.figure(figsize=(7, 6), facecolor='#0d1b14')
    ax = plt.gca()
    ax.set_facecolor('#0d1b14')
    
    ax.scatter(y_actual, y_predicted, color='#10b981', s=80, edgecolors='#34d399', alpha=0.85, zorder=3, label='Predictions')
    min_val = min(min(y_actual), min(y_predicted)) - 0.5
    max_val = max(max(y_actual), max(y_predicted)) + 0.5
    ax.plot([min_val, max_val], [min_val, max_val], '--', color='#f59e0b', linewidth=2, label='Perfect Fit (y = x)')
    
    ax.set_xlabel('Actual Yield (Q/acre)', color='#94a3b8', fontsize=12, labelpad=10)
    ax.set_ylabel('Predicted Yield (Q/acre)', color='#94a3b8', fontsize=12, labelpad=10)
    ax.set_title(f'Actual vs Predicted Yield ({best_model_name})', color='#f8fafc', fontsize=14, fontweight='bold', pad=15)
    ax.tick_params(colors='#cbd5e1', labelsize=10)
    ax.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#e2e8f0')
    ax.grid(True, linestyle=':', alpha=0.2, color='#94a3b8')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#1e293b')
    ax.spines['bottom'].set_color('#1e293b')
    plt.tight_layout()
    plt.savefig('static/img/actual_vs_predicted.png', dpi=200, facecolor='#0d1b14')
    plt.close()
    print("Saved evaluation charts to static/img/")

if __name__ == "__main__":
    train_and_evaluate()
