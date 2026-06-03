import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

st.set_page_config(page_title="Clustering & Route Analysis - Nassau Candy", page_icon="🧬", layout="wide")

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

st.title("🧬 Unsupervised Route Clustering & Routing Analysis")
st.markdown("Multi-dimensional KMeans clustering dividing candy delivery routes into efficiency profiles to isolate system-wide congestion patterns.")

st.markdown('<div class="gradient-bar"></div>', unsafe_allow_html=True)

# Overview of Clusters
st.write("### 📂 Route Cluster Profiles")

cluster_summary = df.groupby('cluster_profile').agg({
    'Order ID': 'count',
    'estimated_distance': 'mean',
    'lead_time': 'mean',
    'Sales': 'mean',
    'profit_margin': 'mean'
}).reset_index()

cluster_summary.columns = [
    'Route Profile', 'Orders Count', 'Avg Distance (Miles)', 
    'Avg Lead Time (Days)', 'Avg Sales ($)', 'Avg Profit Margin (%)'
]
cluster_summary['Avg Profit Margin (%)'] *= 100

st.table(
    cluster_summary.style.background_gradient(subset=['Avg Lead Time (Days)'], cmap='Reds_r')
                        .background_gradient(subset=['Avg Profit Margin (%)'], cmap='Greens')
)

col_c1, col_c2 = st.columns([2, 1])

with col_c1:
    st.write("### 📊 Interactive 3D Route Profiling")
    st.markdown("Hover and rotate to view distance vs lead time vs profit margins clustered in 3D:")
    
    # 3D Scatter plot
    sample_df = df.sample(n=min(1500, len(df)), random_state=42)
    fig_3d = px.scatter_3d(
        sample_df,
        x='estimated_distance',
        y='lead_time',
        z='profit_margin',
        color='cluster_profile',
        opacity=0.8,
        size='Units',
        title="3D Spatial Distribution of Logistics Clusters",
        labels={'estimated_distance': 'Distance (mi)', 'lead_time': 'Lead Time (d)', 'profit_margin': 'Profit Margin'},
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    fig_3d.update_layout(
        margin=dict(l=0, r=0, b=0, t=40),
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='#94a3b8',
        scene=dict(
            xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="#334155", showbackground=False),
            yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="#334155", showbackground=False),
            zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="#334155", showbackground=False)
        )
    )
    st.plotly_chart(fig_3d, use_container_width=True)

with col_c2:
    st.write("### 💡 Clustering Insights")
    st.markdown("""
    <div style="background-color: #0f172a; padding: 20px; border-radius: 12px; border: 1px solid #1e293b; height: 100%;">
        <h4 style="margin-top:0; color: #3b82f6;">🧬 KMeans Partitioning Methodology</h4>
        <p style="color: #94a3b8; font-size: 13px; line-height: 1.6;">
            Our pipeline fits an unsupervised <b>KMeans Clustering</b> model on 4 normalized variables: distance, lead time, transaction sales, and profit margin.
        </p>
        <p style="color: #94a3b8; font-size: 13px; line-height: 1.6;">
            By minimizing the <i>Within-Cluster Sum of Squares (WCSS)</i>, KMeans divides the 10,195 transactions into 4 distinct clusters:
        </p>
        <ul style="color: #94a3b8; font-size: 13px; line-height: 1.6; padding-left: 15px;">
            <li><b>High Efficiency:</b> Low-distance local routes delivering standard or first-class shipments quickly with maximum profit margins.</li>
            <li><b>Critical Risk:</b> Highly distant transit routes taking longer than expected with severe margin compression due to carrier rates.</li>
            <li><b>Long-Haul Premium:</b> Long transits that are delayed but justify their shipping costs through large order sizes.</li>
            <li><b>Local Bottlenecks:</b> Short distance trips that still face delivery delays due to urban congestion.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Choropleth/State Route Profile distribution
st.write("### 🗺️ Cluster Distributions by Customer State")
state_cluster = df.groupby(['State/Province', 'cluster_profile']).size().unstack(fill_value=0).reset_index()

# Find the dominant cluster profile for each state
state_cluster['Dominant Profile'] = state_cluster.set_index('State/Province').idxmax(axis=1).values

fig_state_clust = px.choropleth(
    state_cluster,
    locations='State/Province',
    locationmode="USA-states",
    color='Dominant Profile',
    scope="usa",
    title="Dominant Logistics Cluster Profile by State",
    color_discrete_sequence=px.colors.qualitative.Pastel
)
fig_state_clust.update_layout(
    geo=dict(bgcolor='rgba(0,0,0,0)', landcolor='#1e293b', subunitcolor='#334155'),
    paper_bgcolor='rgba(0,0,0,0)',
    font_color='#94a3b8'
)
st.plotly_chart(fig_state_clust, use_container_width=True)
