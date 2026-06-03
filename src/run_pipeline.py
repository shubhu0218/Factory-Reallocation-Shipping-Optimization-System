import os
import pandas as pd
import numpy as np
import sys

# Ensure project base is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import load_data
from src.feature_engineering import run_feature_engineering
from src.modeling import train_and_evaluate_models
from src.clustering import perform_route_clustering

def main():
    print("====================================================")
    print("Nassau Candy Distributor Logistics Optimization Pipeline")
    print("====================================================")
    
    filepath = 'data/nassau_candy_logistics.csv'
    if not os.path.exists(filepath):
        print(f"Error: Raw dataset not found at {filepath}. Running generator...")
        from data.generate_dataset import generate_data
        generate_data()
        
    print(f"Loading data from {filepath}...")
    df = load_data(filepath)
    print(f"Raw dataset shape: {df.shape}")
    
    print("\nRunning Feature Engineering...")
    df_feat = run_feature_engineering(df)
    print(f"Feature engineering completed. Shape: {df_feat.shape}")
    print("Sample of engineered columns:")
    print(df_feat[['lead_time', 'profit_margin', 'estimated_distance', 'risk_score', 'shipping_efficiency_score']].head(3))
    
    print("\nTraining and Evaluating Models...")
    best_pipeline, metrics_df = train_and_evaluate_models(df_feat)
    print("\nModel Evaluation Summary:")
    print(metrics_df)
    
    print("\nRunning KMeans Clustering on Logistics Routes...")
    df_clustered, centers_df, profiles = perform_route_clustering(df_feat, n_clusters=4)
    print("Clustering completed. Route profiles identified:")
    for cluster_id, profile in profiles.items():
        count = (df_clustered['cluster'] == cluster_id).sum()
        print(f" - Cluster {cluster_id}: {profile} ({count} orders)")
        
    # Save the final enriched dataset with predictions, metrics, and clusters
    enriched_path = 'data/nassau_candy_logistics_enriched.csv'
    df_clustered.to_csv(enriched_path, index=False)
    print(f"\nSaved enriched dataset with features and clusters to {enriched_path}")
    
    print("====================================================")
    print("ML pipeline complete! Ready to run dashboard.")
    print("====================================================")

if __name__ == '__main__':
    main()
