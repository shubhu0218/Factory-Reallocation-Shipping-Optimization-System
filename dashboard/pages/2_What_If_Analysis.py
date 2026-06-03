import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.utils import FACTORY_LOCATIONS, PRODUCT_FACTORY_MAPPING
from src.feature_engineering import compute_simulated_distance

st.set_page_config(page_title="What-If Scenario Analysis - Nassau Candy", page_icon="❓", layout="wide")

# Load CSS
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'custom.css')
    if os.path.exists(css_path):
        with open(css_path, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# Load model and data
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), '../..', 'models', 'best_model.joblib')
    return joblib.load(model_path)

@st.cache_data
def load_data():
    enriched_path = os.path.join(os.path.dirname(__file__), '../..', 'data', 'nassau_candy_logistics_enriched.csv')
    return pd.read_csv(enriched_path)

try:
    model = load_model()
    df = load_data()
except Exception as e:
    st.error(f"Please run the ML training pipeline first. Error loading assets: {e}")
    st.stop()

st.title("❓ What-If Scenario Analysis")
st.markdown("Stress-test your supply chain by comparing shipping delays, operational risks, and profits under fluctuating order volumes and factory-reassignment scenarios.")

st.markdown('<div class="gradient-bar"></div>', unsafe_allow_html=True)

# Controls
col_ctrl, col_main = st.columns([1, 3])

with col_ctrl:
    st.write("### 🎛️ Simulation Modifiers")
    
    # Product selector
    products = sorted(df['Product Name'].unique().tolist())
    selected_product = st.selectbox("Select Product to Analyze", products)
    
    # Factory Multiselect
    factories = list(FACTORY_LOCATIONS.keys())
    selected_factories = st.multiselect("Compare Factories", factories, default=factories)
    
    st.write("---")
    st.write("### 📈 Order Volume Scaling")
    st.markdown("Simulate supply chain bottlenecks during peak holiday demand:")
    volume_scale = st.slider("Simulated Order Volume Scale (x)", 1.0, 3.0, 1.0, 0.1)
    
    # Retrieve product subset
    prod_df = df[df['Product Name'] == selected_product].copy()
    num_orders = len(prod_df)
    
    st.write("---")
    st.metric("Historical Order Count", f"{num_orders:,}")
    st.metric("Simulated Order Count", f"{int(num_orders * volume_scale):,}")

if len(selected_factories) < 2:
    st.warning("Please select at least two factories to perform a comparative what-if analysis.")
    st.stop()

# Perform multi-factory simulation
SHIPPING_RATES = {
    'Same Day': 0.15,
    'First Class': 0.10,
    'Second Class': 0.06,
    'Standard Class': 0.03
}

all_simulated_orders = []
summary_data = []

feature_cols = [
    'Product Name', 'Division', 'Ship Mode', 'Region', 
    'estimated_distance', 'Units', 'Sales', 'Gross Profit', 'Cost', 'Factory'
]

# Scale orders
if volume_scale > 1.0:
    # Resample with replacement to scale volume
    sim_base_df = prod_df.sample(frac=volume_scale, replace=True, random_state=42).copy()
else:
    sim_base_df = prod_df.copy()

for factory_name in selected_factories:
    temp_df = sim_base_df.copy()
    
    sim_distances = []
    sim_profits = []
    sim_costs = []
    
    for idx, row in temp_df.iterrows():
        state = row['State/Province']
        units = row['Units']
        sales = row['Sales']
        ship_mode = row['Ship Mode']
        
        # simulated distance
        sim_dist = compute_simulated_distance(factory_name, state)
        sim_distances.append(sim_dist)
        
        # original production cost
        base_dist = row['estimated_distance']
        rate = SHIPPING_RATES.get(ship_mode, 0.05)
        actual_shipping_cost = (base_dist / 500.0) * rate * units
        production_cost = sales - row['Gross Profit'] - actual_shipping_cost
        
        # simulated shipping cost
        sim_shipping_cost = (sim_dist / 500.0) * rate * units
        sim_profit = sales - production_cost - sim_shipping_cost
        
        # clamp simulated profit
        if sim_profit < -0.1 * sales:
            sim_profit = -0.1 * sales
            
        sim_profits.append(sim_profit)
        sim_costs.append(sales - sim_profit)
        
    temp_df['Factory'] = factory_name
    temp_df['estimated_distance'] = sim_distances
    temp_df['Gross Profit'] = sim_profits
    temp_df['Cost'] = sim_costs
    temp_df['profit_margin'] = np.where(temp_df['Sales'] > 0, temp_df['Gross Profit'] / temp_df['Sales'], 0.0)
    
    # Predict simulated lead times
    X_sim = temp_df[feature_cols]
    predicted_lead_times = model.predict(X_sim)
    
    # Apply a congestion penalty if volume scale increases factory utilization
    # E.g., if volume_scale = 2.0, lead time increases by a small congestion factor
    congestion_penalty = (volume_scale - 1.0) * 0.8
    predicted_lead_times = np.clip(predicted_lead_times + congestion_penalty, 0, None)
    
    temp_df['predicted_lead_time'] = predicted_lead_times
    temp_df['Simulated Factory'] = factory_name
    
    all_simulated_orders.append(temp_df)
    
    # Calculate summary
    summary_data.append({
        'Factory': factory_name,
        'Avg Lead Time (Days)': temp_df['predicted_lead_time'].mean(),
        'Total Gross Profit ($)': temp_df['Gross Profit'].sum(),
        'Avg Distance (Miles)': np.mean(sim_distances),
        'Avg Profit Margin (%)': temp_df['profit_margin'].mean() * 100
    })

merged_sim_df = pd.concat(all_simulated_orders, ignore_index=True)
summary_df = pd.DataFrame(summary_data)

with col_main:
    st.write(f"### 📋 Simulation Summary for {selected_product}")
    
    # Format and display table
    fmt_summary = summary_df.copy()
    fmt_summary['Total Gross Profit ($)'] = fmt_summary['Total Gross Profit ($)'].map('${:,.2f}'.format)
    fmt_summary['Avg Lead Time (Days)'] = fmt_summary['Avg Lead Time (Days)'].round(2)
    fmt_summary['Avg Distance (Miles)'] = fmt_summary['Avg Distance (Miles)'].round(1)
    fmt_summary['Avg Profit Margin (%)'] = fmt_summary['Avg Profit Margin (%)'].round(2)
    
    st.table(fmt_summary)
    
    st.write("### 📦 Lead Time Distribution Comparison")
    st.markdown("Comparing the spread of predicted shipping times (days) across selected factory nodes:")
    
    # Box plot / Violin plot of lead times
    fig_dist = px.box(
        merged_sim_df,
        x='Simulated Factory',
        y='predicted_lead_time',
        color='Simulated Factory',
        title="Delivery Lead Time Distributions (Box Plot)",
        labels={'predicted_lead_time': 'Predicted Lead Time (Days)', 'Simulated Factory': 'Factory Node'}
    )
    fig_dist.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#94a3b8')
    st.plotly_chart(fig_dist, use_container_width=True)
    
    # Column comparison
    col_sc1, col_sc2 = st.columns(2)
    
    with col_sc1:
        # Grouped bar chart comparing profit margins
        fig_prof_margin = px.bar(
            summary_df,
            x='Factory',
            y='Avg Profit Margin (%)',
            color='Factory',
            title='Average Simulated Profit Margin (%)',
            labels={'Avg Profit Margin (%)': 'Profit Margin %'}
        )
        fig_prof_margin.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#94a3b8')
        st.plotly_chart(fig_prof_margin, use_container_width=True)
        
    with col_sc2:
        # Distance comparison
        fig_dist_bar = px.bar(
            summary_df,
            x='Factory',
            y='Avg Distance (Miles)',
            color='Factory',
            title='Average Shipping Distance (Miles)',
            labels={'Avg Distance (Miles)': 'Distance (Miles)'}
        )
        fig_dist_bar.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#94a3b8')
        st.plotly_chart(fig_dist_bar, use_container_width=True)
