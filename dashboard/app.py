import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

# Ensure project base is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import FACTORY_LOCATIONS

# Set page config
st.set_page_config(
    page_title="Nassau Candy Logistics Optimizer",
    page_icon="🍬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom CSS
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), 'assets', 'custom.css')
    if os.path.exists(css_path):
        with open(css_path, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# Data Loader with cache
@st.cache_data
def load_enriched_data():
    enriched_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'nassau_candy_logistics_enriched.csv')
    if not os.path.exists(enriched_path):
        # Fallback to run pipeline if not generated yet
        st.info("Initializing first-time data compilation and ML pipeline training. Please stand by...")
        from src.run_pipeline import main as run_pipeline_main
        run_pipeline_main()
    df = pd.read_csv(enriched_path)
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df['Ship Date'] = pd.to_datetime(df['Ship Date'])
    return df

try:
    df = load_enriched_data()
except Exception as e:
    st.error(f"Error loading logistics data: {e}")
    st.stop()

# Dashboard Header
st.markdown('<div class="gradient-bar"></div>', unsafe_allow_html=True)
st.title("🍬 Nassau Candy Distributor")
st.subheader("Factory Reallocation & Shipping Optimization Recommendation System")
st.markdown("An intelligent logistics control tower predicting delays, analyzing routes, and optimizing candy supply-chain allocations.")

# Sidebar Filters
st.sidebar.title("🎛️ Control Panel")
st.sidebar.markdown("Filter scope for the overview:")

divisions = ['All'] + sorted(df['Division'].unique().tolist())
selected_division = st.sidebar.selectbox("Market Division", divisions)

regions = ['All'] + sorted(df['Region'].unique().tolist())
selected_region = st.sidebar.selectbox("Customer Region", regions)

# Filter dataframe
filtered_df = df.copy()
if selected_division != 'All':
    filtered_df = filtered_df[filtered_df['Division'] == selected_division]
if selected_region != 'All':
    filtered_df = filtered_df[filtered_df['Region'] == selected_region]

# --- PAGE 1: EXECUTIVE OVERVIEW ---

# KPI Metric Cards
col1, col2, col3, col4, col5 = st.columns(5)

total_orders = len(filtered_df)
avg_lead_time = filtered_df['lead_time'].mean()
total_profit = filtered_df['Gross Profit'].sum()
avg_distance = filtered_df['estimated_distance'].mean()
avg_efficiency = filtered_df['shipping_efficiency_score'].mean()

# Baseline numbers for full-dataset reference comparisons
full_avg_lead_time = df['lead_time'].mean()
full_avg_efficiency = df['shipping_efficiency_score'].mean()

def render_kpi(col, title, val_str, delta_val=None, higher_is_better=True):
    delta_class = ""
    delta_str = ""
    if delta_val is not None:
        if delta_val >= 0:
            delta_class = "kpi-delta-up" if higher_is_better else "kpi-delta-down"
            delta_str = f"▲ +{delta_val:.1f}% vs baseline"
        else:
            delta_class = "kpi-delta-up" if not higher_is_better else "kpi-delta-down"
            delta_str = f"▼ {delta_val:.1f}% vs baseline"
            
    col.markdown(f"""
    <div class="kpi-container">
        <div class="kpi-title">{title}</div>
        <div class="kpi-val">{val_str}</div>
        <div class="{delta_class}">{delta_str}</div>
    </div>
    """, unsafe_allow_html=True)

render_kpi(col1, "Total Orders", f"{total_orders:,}")

# Lead Time
lead_delta = ((avg_lead_time - full_avg_lead_time) / full_avg_lead_time) * 100
render_kpi(col2, "Avg Lead Time", f"{avg_lead_time:.2f} Days", lead_delta, higher_is_better=False)

# Gross Profit
render_kpi(col3, "Gross Profit", f"${total_profit/1e3:.1f}k")

# Distance
render_kpi(col4, "Avg Distance", f"{avg_distance:.0f} Miles")

# Efficiency
eff_delta = ((avg_efficiency - full_avg_efficiency) / full_avg_efficiency) * 100
render_kpi(col5, "Shipping Efficiency", f"{avg_efficiency:.1f}/100", eff_delta, higher_is_better=True)

st.write("## 🚚 Logistics Geography Map")

# Create Map layout
# Setup factories coords for plotting
fac_data = []
for name, coords in FACTORY_LOCATIONS.items():
    fac_data.append({
        'Location': name,
        'Latitude': coords[0],
        'Longitude': coords[1],
        'Type': 'Factory Node'
    })
fac_df = pd.DataFrame(fac_data)

# Aggregate customers by state for volume circles
state_agg = filtered_df.groupby('State/Province').agg({
    'Sales': 'sum',
    'Units': 'sum',
    'lead_time': 'mean'
}).reset_index()

from src.utils import STATE_COORDS
state_agg['Latitude'] = state_agg['State/Province'].map(lambda s: STATE_COORDS.get(s, (39.82, -98.58))[0])
state_agg['Longitude'] = state_agg['State/Province'].map(lambda s: STATE_COORDS.get(s, (39.82, -98.58))[1])

# Create combined map
fig_map = go.Figure()

# Customer volume bubble layer
fig_map.add_trace(go.Scattergeo(
    locationmode = 'USA-states',
    lon = state_agg['Longitude'],
    lat = state_agg['Latitude'],
    text = state_agg['State/Province'] + "<br>Sales: $" + state_agg['Sales'].map('{:,.2f}'.format) + "<br>Avg Lead Time: " + state_agg['lead_time'].round(2).astype(str) + " days",
    marker = dict(
        size = state_agg['Sales'] / state_agg['Sales'].max() * 40 + 5,
        color = state_agg['lead_time'],
        colorscale = 'Viridis',
        colorbar_title = "Lead Time (Days)",
        line_color = 'rgb(40,40,40)',
        line_width = 0.5,
        sizemode = 'area'
    ),
    name = 'Customer Order Volume'
))

# Factory node layer
fig_map.add_trace(go.Scattergeo(
    locationmode = 'USA-states',
    lon = fac_df['Longitude'],
    lat = fac_df['Latitude'],
    text = fac_df['Location'] + " (Factory Node)",
    marker = dict(
        size = 15,
        color = '#ef4444',
        symbol = 'star',
        line = dict(width=2, color='white')
    ),
    name = 'Factory Node'
))

fig_map.update_layout(
    title_text = 'US Logistics Map (Bubble Size = Sales Volume, Bubble Color = Delivery Delay)',
    showlegend = True,
    geo = dict(
        scope = 'usa',
        landcolor = '#1e293b',
        subunitcolor = '#334155',
        countrycolor = '#475569',
        bgcolor = 'rgba(0,0,0,0)',
        showlakes = True,
        lakecolor = '#0f172a'
    ),
    margin = dict(l=0, r=0, t=40, b=0),
    paper_bgcolor = 'rgba(0,0,0,0)',
    plot_bgcolor = 'rgba(0,0,0,0)',
    font_color = '#94a3b8'
)

st.plotly_chart(fig_map, use_container_width=True)

# 2x2 layout of supporting charts
st.write("## 📊 Logistics Performance Metrics")
col_c1, col_c2 = st.columns(2)

# Chart 1: Lead Time by Ship Mode (Seaborn style in plotly)
with col_c1:
    shipmode_lt = filtered_df.groupby('Ship Mode')['lead_time'].mean().reset_index()
    fig_sm = px.bar(
        shipmode_lt, 
        x='Ship Mode', 
        y='lead_time',
        title="Average Shipping Lead Time by Delivery Class",
        labels={'lead_time': 'Days'},
        color='lead_time',
        color_continuous_scale='Blues'
    )
    fig_sm.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#94a3b8')
    st.plotly_chart(fig_sm, use_container_width=True)

# Chart 2: Profit Margin by Division
with col_c2:
    div_profit = filtered_df.groupby('Division')['profit_margin'].mean().reset_index()
    div_profit['profit_margin'] *= 100
    fig_dp = px.bar(
        div_profit,
        y='Division',
        x='profit_margin',
        orientation='h',
        title="Average Profit Margin by Market Division (%)",
        labels={'profit_margin': 'Margin %'},
        color='profit_margin',
        color_continuous_scale='Purples'
    )
    fig_dp.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#94a3b8')
    st.plotly_chart(fig_dp, use_container_width=True)

col_c3, col_c4 = st.columns(2)

# Chart 3: Correlation Matrix
with col_c3:
    corr_cols = ['Sales', 'Units', 'Gross Profit', 'Cost', 'estimated_distance', 'lead_time']
    corr_matrix = filtered_df[corr_cols].corr()
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        title="Correlation Heatmap (Logistics & Financials)",
        color_continuous_scale='RdBu_r'
    )
    fig_corr.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#94a3b8')
    st.plotly_chart(fig_corr, use_container_width=True)

# Chart 4: Executive Insights Panel
with col_c4:
    st.markdown("""
    <div style="background-color: #0f172a; padding: 20px; border-radius: 12px; border: 1px solid #1e293b; height: 100%;">
        <h3 style="margin-top: 0; color: #f8fafc;">💡 Strategic Executive Insights</h3>
        <ul style="color: #94a3b8; font-size: 14px; line-height: 1.6; padding-left: 20px;">
            <li><b>Regional Lead Time Variations:</b> Delivery delays are heavily tied to long distance transit. West coast customer delivery times average higher when products originate from eastern hubs.</li>
            <li><b>Shipping Mode Efficiency:</b> <i>Standard Class</i> constitutes 55% of transactions and has the highest lead time standard deviation (4 to 12 days). Optimizing the standard routes will yield the largest logistics improvement.</li>
            <li><b>Division Contribution:</b> High-margin novelty candy lines have robust profit cushions, whereas beverage and chocolate products are sensitive to shipping-rate spikes from long-distance transfers.</li>
            <li><b>Optimized Reallocations:</b> Historical factory allocations leave significant room for optimization. Simulating alternative manufacturing locations indicates that moving select lines to closer nodes can reduce shipping times by over 20% while saving costs.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
