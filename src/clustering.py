import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def perform_route_clustering(df, n_clusters=4):
    """
    Perform KMeans clustering on the logistics data to identify patterns 
    of speed, distance, sales, and profitability.
    """
    df_clust = df.copy()
    
    # 1. Select features for clustering
    features = ['estimated_distance', 'lead_time', 'Sales', 'profit_margin']
    
    # Scale features
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df_clust[features])
    
    # 2. Fit KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_clust['cluster'] = kmeans.fit_predict(scaled_features)
    
    # 3. Analyze cluster profiles to assign business semantic names
    cluster_centers = kmeans.cluster_centers_
    # Invert scaling to understand real centers
    centers_original = scaler.inverse_transform(cluster_centers)
    centers_df = pd.DataFrame(centers_original, columns=features)
    
    # We will determine profiles dynamically based on original centroids
    profiles = {}
    for cluster_id in range(n_clusters):
        row = centers_df.iloc[cluster_id]
        
        # Simple heuristic assignment
        dist = row['estimated_distance']
        lead = row['lead_time']
        sales = row['Sales']
        margin = row['profit_margin']
        
        # Decide profile names
        if lead > df_clust['lead_time'].median() and dist > df_clust['estimated_distance'].median():
            if margin < df_clust['profit_margin'].median():
                profiles[cluster_id] = "Critical Risk (Long Haul, Low Margin)"
            else:
                profiles[cluster_id] = "Long-Haul Premium (Slow but Profitable)"
        elif lead <= df_clust['lead_time'].median() and dist <= df_clust['estimated_distance'].median():
            if margin >= df_clust['profit_margin'].median():
                profiles[cluster_id] = "High Efficiency (Local & High Margin)"
            else:
                profiles[cluster_id] = "Standard Proximity (Local, Low Profit)"
        elif dist > df_clust['estimated_distance'].median():
            profiles[cluster_id] = "Distant Transit (Moderate Efficiency)"
        else:
            profiles[cluster_id] = "Local Bottlenecks (Short Distance, High Delay)"
            
    # Map profiles
    df_clust['cluster_profile'] = df_clust['cluster'].map(profiles)
    
    return df_clust, centers_df, profiles
