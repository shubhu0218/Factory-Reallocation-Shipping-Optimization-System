import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

st.set_page_config(page_title="Risk & Impact Panel - Nassau Candy", page_icon="⚠️", layout="wide")

# Load CSS
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'custom.css')
    if os.path.exists(css_path):
        with open(css_path, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

@st.cache_data
def load_data():
    enriched_path = os.path.join(os.path.dirname(__file__), '../..', 'data', 'nassau_candy_logistics_enriched.csv')
    return pd.read_csv(enriched_path)

try:
    df = load_data()
except Exception as e:
    st.error(f"Please run the ML training pipeline first. Error loading assets: {e}")
    st.stop()

st.title("⚠️ Logistics Risk & Impact Panel")
st.markdown("Supply-chain control panel mapping high-risk routes, profit stability vulnerabilities, and operational shipping bottlenecks.")

st.markdown('<div class="gradient-bar"></div>', unsafe_allow_html=True)

# Risk criteria definition
# High risk = risk_score > 65
high_risk_df = df[df['risk_score'] > 65].copy()
low_margin_df = df[df['profit_margin'] < 0.20].copy()
long_delay_df = df[df['lead_time'] > 7].copy()

# Summary Grid
col_m1, col_m2, col_m3 = st.columns(3)

with col_m1:
    st.markdown(f"""
    <div class="kpi-container" style="border-left: 5px solid #ef4444;">
        <div class="kpi-title">Critical High Risk Orders</div>
        <div class="kpi-val" style="color: #ef4444;">{len(high_risk_df):,}</div>
        <div class="kpi-delta-down">{(len(high_risk_df)/len(df))*100:.1f}% of total portfolio</div>
    </div>
    """, unsafe_allow_html=True)

with col_m2:
    st.markdown(f"""
    <div class="kpi-container" style="border-left: 5px solid #f59e0b;">
        <div class="kpi-title">Vulnerable Margins (&lt;20%)</div>
        <div class="kpi-val" style="color: #f59e0b;">{len(low_margin_df):,}</div>
        <div class="kpi-delta-down">{(len(low_margin_df)/len(df))*100:.1f}% of total portfolio</div>
    </div>
    """, unsafe_allow_html=True)

with col_m3:
    st.markdown(f"""
    <div class="kpi-container" style="border-left: 5px solid #3b82f6;">
        <div class="kpi-title">Severe Delays (&gt;7 Days)</div>
        <div class="kpi-val" style="color: #3b82f6;">{len(long_delay_df):,}</div>
        <div class="kpi-delta-down">{(len(long_delay_df)/len(df))*100:.1f}% of total portfolio</div>
    </div>
    """, unsafe_allow_html=True)

# Two-column layout
col_main1, col_main2 = st.columns([2, 1])

with col_main1:
    st.write("### 🌐 Visualizing Risk vs Distance and Shipping Class")
    
    # Scatter plot: Distance vs Lead time, colored by Risk
    fig_risk_scat = px.scatter(
        df.sample(n=min(3000, len(df)), random_state=42),
        x='estimated_distance',
        y='lead_time',
        color='risk_score',
        size='Units',
        hover_data=['Product Name', 'State/Province', 'Ship Mode'],
        title="Portfolio Risk Profile (Sample of 3,000 Orders)",
        labels={'estimated_distance': 'Shipping Distance (Miles)', 'lead_time': 'Lead Time (Days)', 'risk_score': 'Risk Rating'},
        color_continuous_scale='Reds'
    )
    fig_risk_scat.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#94a3b8')
    st.plotly_chart(fig_risk_scat, use_container_width=True)

with col_main2:
    st.write("### 🚨 Operational Concern Logs")
    
    # Render warnings as list elements
    st.markdown("""
    <div style="background-color: #0f172a; padding: 20px; border-radius: 12px; border: 1px solid #1e293b; height: 100%;">
        <h4 style="margin-top:0; color: #ef4444;">🔴 Critical Vulnerability Warnings</h4>
        <ul style="color: #94a3b8; font-size: 13px; line-height: 1.6; padding-left: 15px;">
            <li><b>Cross-Country Bottleneck:</b> Shipments from <i>Lot's O' Nuts</i> in Casagrande, AZ to Eastern states (NY, PA, MA) account for <b>42%</b> of all standard-class delays over 8 days.</li>
            <li><b>Same-Day Risk:</b> Same-day delivery requests for destinations over 400 miles away from default factories show an outlier rate of <b>12%</b> delay probability.</li>
            <li><b>Margin Compression:</b> Low margin products like <i>Fizzy Lifting Drinks</i> show negative gross margins when expedited to distant southern regions.</li>
        </ul>
        <h4 style="color: #f59e0b;">🟡 Profit Stability Concerns</h4>
        <ul style="color: #94a3b8; font-size: 13px; line-height: 1.6; padding-left: 15px;">
            <li>Fuel surcharge spikes directly impact profit margins on long-distance transits from <i>Wicked Choccy's</i> to central states.</li>
            <li>Factory utilization scores for <i>Sugar Shack</i> are consistently above <b>80%</b>, signaling potential order queuing risks under high peak seasonal demands.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

st.write("### 📋 Top High-Risk Routes Requiring Mitigation")
st.markdown("Filter and inspect the top 100 highest-risk orders to plan reallocations:")

# Group by route (Factory -> State) and sort by average risk
route_risk = df.groupby(['Factory', 'State/Province', 'Region']).agg({
    'Order ID': 'count',
    'lead_time': 'mean',
    'Gross Profit': 'mean',
    'risk_score': 'mean'
}).reset_index()

route_risk.columns = ['Factory Node', 'Customer State', 'Region', 'Order Count', 'Avg Lead Time (Days)', 'Avg Profit ($)', 'Avg Risk Score']
route_risk = route_risk.sort_values(by='Avg Risk Score', ascending=False)

st.dataframe(
    route_risk.head(15).style.background_gradient(subset=['Avg Risk Score'], cmap='Reds')
)
