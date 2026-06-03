import os
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from src.preprocessing import prepare_data_for_modeling, get_preprocessor

def train_and_evaluate_models(df_feat):
    """Train LR, RF, and GBR, evaluate performance, and save the best model."""
    print("Preparing data for modeling...")
    X_train, X_test, y_train, y_test, cat_cols, num_cols = prepare_data_for_modeling(df_feat)
    
    # Set up preprocessor
    preprocessor = get_preprocessor(cat_cols, num_cols)
    
    # Models to train
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting Regressor': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    pipelines = {}
    
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    
    print("Training models...")
    for name, regressor in models.items():
        # Build complete pipeline
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', regressor)
        ])
        
        # Fit pipeline
        pipeline.fit(X_train, y_train)
        pipelines[name] = pipeline
        
        # Predict and evaluate
        y_pred = pipeline.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2
        }
        print(f"{name} trained: RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")
        
    # Convert results to DataFrame
    metrics_df = pd.DataFrame(results).T
    metrics_df.to_csv('outputs/model_comparison.csv')
    print("Model comparison metrics saved to outputs/model_comparison.csv")
    
    # Determine the best model (using minimum RMSE)
    best_model_name = metrics_df['RMSE'].idxmin()
    best_pipeline = pipelines[best_model_name]
    print(f"Best performing model: {best_model_name}")
    
    # Save the best model pipeline
    model_path = 'models/best_model.joblib'
    joblib.dump(best_pipeline, model_path)
    print(f"Saved best model pipeline to {model_path}")
    
    # Save a metadata file indicating which model was selected
    with open('models/model_info.txt', 'w') as f:
        f.write(f"Best Model: {best_model_name}\n")
        f.write(f"RMSE: {results[best_model_name]['RMSE']:.4f}\n")
        f.write(f"R2: {results[best_model_name]['R2']:.4f}\n")
        
    # Feature Importance (Extract from best model if tree-based, else extract from RF for plotting)
    extract_feature_importance(pipelines, cat_cols, num_cols)
    
    return best_pipeline, metrics_df

def extract_feature_importance(pipelines, cat_cols, num_cols):
    """Extract and save feature importances for visualization (from Random Forest as tree reference)."""
    rf_pipeline = pipelines.get('Random Forest Regressor')
    if rf_pipeline is None:
        return
        
    # Get feature names after one-hot encoding
    preprocessor = rf_pipeline.named_steps['preprocessor']
    onehot_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    
    # Get encoded feature names
    try:
        cat_features_encoded = list(onehot_encoder.get_feature_names_out(cat_cols))
    except AttributeError:
        # Compatibility with older scikit-learn
        cat_features_encoded = list(onehot_encoder.get_feature_names(cat_cols))
        
    all_features = num_cols + cat_features_encoded
    
    # Get importances
    importances = rf_pipeline.named_steps['regressor'].feature_importances_
    
    # Group importances back to high-level features for cleaner dashboard charting
    grouped_importance = {}
    for feat, imp in zip(all_features, importances):
        # Find which base column this belongs to
        found = False
        for base in cat_cols + num_cols:
            if feat.startswith(base):
                grouped_importance[base] = grouped_importance.get(base, 0) + imp
                found = True
                break
        if not found:
            grouped_importance[feat] = imp
            
    feat_imp_df = pd.DataFrame(list(grouped_importance.items()), columns=['Feature', 'Importance'])
    feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False)
    feat_imp_df.to_csv('outputs/feature_importances.csv', index=False)
    print("Feature importances saved to outputs/feature_importances.csv")
