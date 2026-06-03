import pandas as pd
import numpy as np
from geopy.distance import geodesic
from src.utils import FACTORY_LOCATIONS, get_state_coords

def compute_distances(df):
    """Calculate geodesic distances between default factory and customer state coordinates."""
    distances = []
    for idx, row in df.iterrows():
        factory = row['Factory']
        state = row['State/Province']
        
        # Get factory coordinates
        if factory in FACTORY_LOCATIONS:
            fac_coords = FACTORY_LOCATIONS[factory]
        else:
            fac_coords = (39.8283, -98.5795) # Default US center if not matched
            
        cust_coords = get_state_coords(state)
        
        # Calculate geodesic distance in miles
        try:
            dist = geodesic(fac_coords, cust_coords).miles
        except Exception:
            # Fallback to math-based calculation if geopy fails
            lat1, lon1 = fac_coords
            lat2, lon2 = cust_coords
            R = 3958.8
            dlat = np.radians(lat2 - lat1)
            dlon = np.radians(lon2 - lon1)
            a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
            c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
            dist = R * c
            
        distances.append(dist)
    return distances

def compute_simulated_distance(factory_name, state_name):
    """Helper to calculate distance for scenario simulations."""
    fac_coords = FACTORY_LOCATIONS.get(factory_name, (39.8283, -98.5795))
    cust_coords = get_state_coords(state_name)
    try:
        return geodesic(fac_coords, cust_coords).miles
    except Exception:
        lat1, lon1 = fac_coords
        lat2, lon2 = cust_coords
        R = 3958.8
        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)
        a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
        return R * c

def run_feature_engineering(df):
    """Run full feature engineering pipeline on Nassau Candy logistics dataset."""
    df_feat = df.copy()
    
    # 1. Shipping Lead Time
    df_feat['lead_time'] = (df_feat['Ship Date'] - df_feat['Order Date']).dt.days
    df_feat['lead_time'] = df_feat['lead_time'].clip(lower=0) # ensure non-negative
    
    # Map factory for calculations if not present
    if 'Factory' not in df_feat.columns:
        from src.utils import PRODUCT_FACTORY_MAPPING
        df_feat['Factory'] = df_feat['Product Name'].map(PRODUCT_FACTORY_MAPPING)
        
    # 2. Profit Margin
    # Safe division: if Sales is 0, margin is 0
    df_feat['profit_margin'] = np.where(
        df_feat['Sales'] > 0, 
        df_feat['Gross Profit'] / df_feat['Sales'], 
        0.0
    )
    
    # 3. Estimated Distance
    df_feat['estimated_distance'] = compute_distances(df_feat)
    
    # 4. Profit Per Unit
    df_feat['profit_per_unit'] = np.where(
        df_feat['Units'] > 0,
        df_feat['Gross Profit'] / df_feat['Units'],
        0.0
    )
    
    # 5. Shipping Efficiency Score
    # Lower lead time and lower distance is more efficient. Normalized to [0, 100]
    # Max metrics for scale
    max_lead = max(df_feat['lead_time'].max(), 1)
    max_dist = max(df_feat['estimated_distance'].max(), 1)
    
    lead_eff = 1.0 - (df_feat['lead_time'] / max_lead)
    dist_eff = 1.0 - (df_feat['estimated_distance'] / max_dist)
    df_feat['shipping_efficiency_score'] = (0.6 * lead_eff + 0.4 * dist_eff) * 100.0
    
    # 6. Factory Utilization Score
    # Total units assigned to each factory relative to a baseline capacity (e.g., sum of units at factory)
    # Let's compute actual unit volumes per factory, and create a score relative to a max threshold
    fac_volumes = df_feat.groupby('Factory')['Units'].transform('sum')
    max_fac_vol = df_feat.groupby('Factory')['Units'].sum().max()
    # Dynamic capacity utilization between 45% and 85% for realistic variance
    df_feat['factory_utilization_score'] = (fac_volumes / max_fac_vol) * 100.0
    
    # 7. Risk Score
    # Risk is higher for long distance, long lead times, express shipping methods with delay, and negative/low profit margins
    # Scale variables [0, 1]
    norm_dist = df_feat['estimated_distance'] / max_dist
    norm_lead = df_feat['lead_time'] / max_lead
    # low margins = high risk
    norm_margin_risk = 1.0 - ((df_feat['profit_margin'] + 1.0) / 2.0).clip(0, 1) # normalize margin to positive risk
    
    # Combined weighted risk
    df_feat['risk_score'] = (0.35 * norm_dist + 0.35 * norm_lead + 0.30 * norm_margin_risk) * 100.0
    
    return df_feat
