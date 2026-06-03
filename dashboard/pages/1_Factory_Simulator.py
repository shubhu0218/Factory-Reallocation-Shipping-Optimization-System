import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.utils import PRODUCT_FACTORY_MAPPING
from src.simulation import simulate_factory_reassignment

# Page setup
st.set_page_config(page_title="Factory Optimization Simulator - Nassau Candy", page_icon="⚙️", layout="wide")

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

st.title("⚙️ Factory Optimization Simulator")
st.markdown("Simulate moving product manufacturing across all 5 factory nodes to identify the most efficient location based on delivery speed, cost, and logistics risk profiles.")

st.markdown('<div class="gradient-bar"></div>', unsafe_allow_html=True)

# Layout
col_ctrl, col_main = st.columns([1, 3])

with col_ctrl:
    st.write("### 🎛️ Simulation Controls")
    
    # 1. Product selection
    products = sorted(df['Product Name'].unique().tolist())
    selected_product = st.selectbox("Select Candy Product", products)
    
    st.write("---")
    st.write("### ⚖️ Optimization Priorities")
    st.markdown("Adjust priorities to recalculate recommendation scores:")
    
    # 2. Priority sliders
    speed_weight = st.slider("Delivery Speed Priority", 0.0, 1.0, 0.6, 0.1)
    profit_weight = st.slider("Profit Retention Priority", 0.0, 1.0, 0.5, 0.1)
    risk_weight = st.slider("Risk Avoidance Priority", 0.0, 1.0, 0.4, 0.1)
    
    # Get current assignment details
    current_fac = PRODUCT_FACTORY_MAPPING.get(selected_product, "Unknown")
    st.info(f"**Current Factory:**\n{current_fac}")

# Run simulation
results = simulate_factory_reassignment(
    df, selected_product, model, 
    speed_weight=speed_weight, 
    profit_weight=profit_weight, 
    risk_weight=risk_weight
)

if "error" in results:
    st.error(results["error"])
    st.stop()

with col_main:
    # 1. Recommendation Alert banner
    rec_fac = results['recommended_factory']
    lt_reduction = results['expected_lead_time_reduction_pct']
    profit_stability = results['expected_profit_stability']
    confidence = results['confidence_score']
    
    # Decide banner class
    if rec_fac == results['baseline_factory']:
        st.markdown(f"""
        <div class="alert-card alert-warning">
            <h3>🛡️ Retain Current Allocation</h3>
            <p>The current assignment (<b>{rec_fac}</b>) remains optimal based on your speed, profit, and risk parameters. No reallocation is recommended at this time.</p>
            <p><b>Confidence Rating:</b> {confidence}%</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        profit_text = f"retains {profit_stability*100:.1f}% of baseline profits" if profit_stability < 1.0 else f"increases profit margins by {(profit_stability-1)*100:.1f}%"
        st.markdown(f"""
        <div class="alert-card alert-success">
            <h3>⚡ Reallocation Recommended!</h3>
            <p>Moving <b>{selected_product}</b> from <b>{results['baseline_factory']}</b> to <b>{rec_fac}</b> is highly recommended.</p>
            <ul>
                <li><b>Lead Time Improvement:</b> Deliveries will be <b>{lt_reduction:.1f}% faster</b> (from {results['baseline_lead_time']:.2f} days down to {results['details'][0]['predicted_lead_time']:.2f} days on average).</li>
                <li><b>Profit Impact:</b> Simulated shift {profit_text} (adjusted for geodesic B2B shipping rate changes).</li>
                <li><b>System Confidence:</b> {confidence}% (based on sample size of {len(df[df['Product Name']==selected_product])} historical orders).</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
    st.write("### 📊 Factory Comparison Matrix")
    
    # Build clean output table
    details_df = pd.DataFrame(results['details'])
    
    # Format table for presentation
    disp_df = details_df.copy()
    disp_df.columns = [
        'Factory Node', 'Predicted Lead Time (Days)', 'Simulated Total Profit ($)', 
        'Avg Distance (Miles)', 'Avg Risk Score (0-100)', 'Optimization Score', 
        'Days Saved', 'Profit Ratio', 'Current Assignment'
    ]
    
    # Sort by score
    disp_df = disp_df.sort_values(by='Optimization Score', ascending=False)
    
    st.dataframe(
        disp_df[[
            'Factory Node', 'Current Assignment', 'Predicted Lead Time (Days)', 
            'Simulated Total Profit ($)', 'Avg Distance (Miles)', 
            'Avg Risk Score (0-100)', 'Optimization Score'
        ]].style.highlight_max(subset=['Optimization Score'], color='#1e3a8a')
                  .highlight_min(subset=['Predicted Lead Time (Days)'], color='#065f46')
    )
    
    st.write("### 📈 Visualizing Scenario Tradeoffs")
    
    col_g1, col_g2 = st.columns(2)
    
    with col_g1:
        # Chart 1: Optimization Score Bar Chart
        colors = ['#3b82f6' if not r['is_current'] else '#f59e0b' for r in results['details']]
        # Re-sort results to match details_df sorting
        sorted_details = sorted(results['details'], key=lambda x: x['optimization_score'], reverse=True)
        colors_sorted = ['#10b981' if r['Factory'] == rec_fac else ('#f59e0b' if r['is_current'] else '#3b82f6') for r in sorted_details]
        
        fig_score = px.bar(
            sorted_details,
            x='Factory',
            y='optimization_score',
            title='Optimization Score by Factory (Green = Recommended, Orange = Current)',
            labels={'optimization_score': 'Recommendation Score', 'Factory': 'Factory Node'},
            color='Factory',
            color_discrete_map={r['Factory']: colors_sorted[idx] for idx, r in enumerate(sorted_details)}
        )
        fig_score.update_layout(showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#94a3b8')
        st.plotly_chart(fig_score, use_container_width=True)
        
    with col_g2:
        # Chart 2: Lead time vs Profit scatter tradeoff
        fig_trade = px.scatter(
            results['details'],
            x='predicted_lead_time',
            y='total_profit',
            text='Factory',
            size='optimization_score',
            color='avg_risk_score',
            title='Trade-off Analysis (Lower Lead Time & Higher Profit = Better)',
            labels={'predicted_lead_time': 'Predicted Lead Time (Days)', 'total_profit': 'Simulated Profit ($)', 'avg_risk_score': 'Risk'},
            color_continuous_scale='Reds_r'
        )
        fig_trade.update_traces(textposition='top center', marker=dict(line=dict(width=1, color='white')))
        fig_trade.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#94a3b8')
        st.plotly_chart(fig_trade, use_container_width=True)
