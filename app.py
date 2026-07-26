import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Import custom modules
from src.data_loader import get_mutual_funds, fetch_latest_nav, fetch_historical_nav
from src.portfolio_optimizer import optimize_portfolio, calculate_portfolio_metrics
from src.clustering import perform_clustering, RISK_MAPPING
from src.forecaster import forecast_nav

# Set page configurations
st.set_page_config(
    page_title="InvestiSphere | Mutual Fund Analytics & Portfolio Optimizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium dark styling
st.markdown("""
<style>
    /* Main Layout */
    .reportview-container {
        background: #0f111a;
    }
    .main {
        background-color: #0d0e15;
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Headers styling */
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }
    
    /* Metrics Custom Styles */
    div[data-testid="metric-container"] {
        background: rgba(26, 30, 41, 0.65);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 18px 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.4);
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 700;
        color: #ffffff;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Tabs & Widgets styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(17, 24, 39, 0.5);
        padding: 6px;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        padding: 0px 20px;
        background-color: transparent;
        border-radius: 8px;
        color: #94a3b8;
        font-weight: 500;
        border: none !important;
        transition: all 0.25s ease;
    }
    .stTabs [aria-selected="true"] {
        background-color: #6366f1 !important;
        color: white !important;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.25);
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0b0c10;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Cards and Containers */
    .custom-card {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #0d0e15;
    }
    ::-webkit-scrollbar-thumb {
        background: #2d3748;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #4a5568;
    }
</style>
""", unsafe_allow_html=True)

# Load data
df_funds = get_mutual_funds()

# Application Title
st.markdown("""
<div style="padding: 10px 0px 20px 0px;">
    <h1 style="color: #ffffff; margin-bottom: 0px; font-size: 2.8rem;">📊 InvestiSphere</h1>
    <p style="color: #6366f1; font-size: 1.1rem; margin-top: 5px; font-weight: 500;">
        Machine Learning-Driven Mutual Fund Analytics & Portfolio Optimizer
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar Filter & Config
st.sidebar.markdown("""
<div style="padding-bottom: 10px;">
    <h3 style="color: white; margin-bottom: 5px;">🔧 Operations & Settings</h3>
    <hr style="margin-top: 5px; margin-bottom: 15px; border-color: rgba(255,255,255,0.1);">
</div>
""", unsafe_allow_html=True)

# Navigation selection
navigation = st.sidebar.radio(
    "Choose Module:",
    [
        "📊 Dashboard Overview",
        "🔍 Dynamic Fund Screener",
        "📈 Portfolio Optimizer (MPT)",
        "🤖 ML Fund Clustering",
        "🔮 NAV Time-Series Forecast"
    ]
)

st.sidebar.markdown("<br><hr style='border-color: rgba(255,255,255,0.1);'><br>", unsafe_allow_html=True)
st.sidebar.info(
    "💡 **DS Portfolio Project**\n\n"
    "This web application demonstrates financial engineering, K-Means clustering, "
    "time-series forecasting, and interactive data visualization for recruiters."
)

# ----------------- 1. DASHBOARD OVERVIEW -----------------
if navigation == "📊 Dashboard Overview":
    st.markdown("### 📊 Market & Scheme Overview")
    
    # Calculate key metrics
    total_funds = len(df_funds)
    avg_3y_ret = df_funds['return_3y'].mean()
    avg_exp_ratio = df_funds['expense_ratio'].mean()
    best_perf_amc = df_funds.groupby(df_funds['scheme_name'].apply(lambda x: x.split()[0]))['return_3y'].mean().idxmax()
    
    # Render KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Funds Analyzed", f"{total_funds}")
    with col2:
        st.metric("Avg. 3-Year Return", f"{avg_3y_ret:.2f}%")
    with col3:
        st.metric("Avg. Expense Ratio", f"{avg_exp_ratio:.2f}%")
    with col4:
        st.metric("Top Performing AMC", f"{best_perf_amc} Mutual Fund")
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Create two columns for visualizations
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.markdown("#### Assets Under Management (AUM) Distribution by Category")
        fig_aum = px.pie(
            df_funds, 
            values='aum_cr', 
            names='category', 
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Pastel,
            labels={'aum_cr': 'Total AUM (₹ Cr)', 'category': 'Category'}
        )
        fig_aum.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            margin=dict(t=30, b=30, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig_aum, use_container_width=True)
        
    with chart_col2:
        st.markdown("#### Performance vs Risk Level")
        # Map Risk Level for sorting
        df_risk_plot = df_funds.copy()
        df_risk_plot['risk_score'] = df_risk_plot['risk_level'].map(RISK_MAPPING)
        df_risk_plot = df_risk_plot.sort_values('risk_score')
        
        fig_risk = px.box(
            df_risk_plot,
            x='risk_level',
            y='return_3y',
            color='category',
            color_discrete_sequence=px.colors.qualitative.Safe,
            labels={'return_3y': '3-Year Return (%)', 'risk_level': 'Risk Level'}
        )
        fig_risk.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            xaxis=dict(showgrid=False, linecolor='rgba(255,255,255,0.1)'),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.1)'),
            margin=dict(t=30, b=30, l=10, r=10)
        )
        st.plotly_chart(fig_risk, use_container_width=True)
        
    # Additional visualizations
    st.markdown("<br>#### Category-wise Performance & Cost Analysis", unsafe_allow_html=True)
    
    # Group by category
    df_cat = df_funds.groupby('category').agg({
        'return_1y': 'mean',
        'return_3y': 'mean',
        'return_5y': 'mean',
        'expense_ratio': 'mean'
    }).reset_index()
    
    cat_col1, cat_col2 = st.columns(2)
    with cat_col1:
        # Returns bar chart
        df_melt = pd.melt(df_cat, id_vars=['category'], value_vars=['return_1y', 'return_3y', 'return_5y'],
                          var_name='Period', value_name='Avg Return')
        df_melt['Period'] = df_melt['Period'].map({'return_1y': '1-Year', 'return_3y': '3-Year', 'return_5y': '5-Year'})
        
        fig_cat_ret = px.bar(
            df_melt,
            x='category',
            y='Avg Return',
            color='Period',
            barmode='group',
            color_discrete_sequence=['#818cf8', '#6366f1', '#4f46e5'],
            labels={'Avg Return': 'Avg Return (%)', 'category': 'Category'}
        )
        fig_cat_ret.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            xaxis=dict(showgrid=False, linecolor='rgba(255,255,255,0.1)'),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.1)'),
            margin=dict(t=10, b=10, l=10, r=10)
        )
        st.plotly_chart(fig_cat_ret, use_container_width=True)
        
    with cat_col2:
        # Expense ratio comparison
        fig_cat_exp = px.bar(
            df_cat.sort_values('expense_ratio'),
            x='expense_ratio',
            y='category',
            orientation='h',
            color='expense_ratio',
            color_continuous_scale='electric',
            labels={'expense_ratio': 'Average Expense Ratio (%)', 'category': 'Category'}
        )
        fig_cat_exp.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.1)'),
            yaxis=dict(showgrid=False, linecolor='rgba(255,255,255,0.1)'),
            coloraxis_showscale=False,
            margin=dict(t=10, b=10, l=10, r=10)
        )
        st.plotly_chart(fig_cat_exp, use_container_width=True)

# ----------------- 2. DYNAMIC SCREENER -----------------
elif navigation == "🔍 Dynamic Fund Screener":
    st.markdown("### 🔍 Dynamic Scoring & Fund Screener")
    st.markdown(
        "Adjust the weights below to customize the scoring model. The algorithm scales the parameters "
        "and computes a custom suitability score for all mutual fund schemes."
    )
    
    # Sidebar scoring config
    st.sidebar.markdown("### 🎯 Weight Configuration")
    w_3y = st.sidebar.slider("3-Year Return Weight", 0.0, 1.0, 0.40, 0.05)
    w_5y = st.sidebar.slider("5-Year Return Weight", 0.0, 1.0, 0.20, 0.05)
    w_1y = st.sidebar.slider("1-Year Return Weight", 0.0, 1.0, 0.10, 0.05)
    w_exp = st.sidebar.slider("Expense Ratio Weight (Lower is better)", 0.0, 1.0, 0.15, 0.05)
    w_risk = st.sidebar.slider("Risk Rating Weight (Lower is better)", 0.0, 1.0, 0.15, 0.05)
    
    # Normalize weights so they sum to 1.0
    sum_w = w_3y + w_5y + w_1y + w_exp + w_risk
    if sum_w > 0:
        w_3y_n = w_3y / sum_w
        w_5y_n = w_5y / sum_w
        w_1y_n = w_1y / sum_w
        w_exp_n = w_exp / sum_w
        w_risk_n = w_risk / sum_w
    else:
        w_3y_n = w_5y_n = w_1y_n = w_exp_n = w_risk_n = 0.2
        
    st.sidebar.markdown(
        f"<small>Normalized Weights:<br>"
        f"• 3Y Return: {w_3y_n:.2f}<br>"
        f"• 5Y Return: {w_5y_n:.2f}<br>"
        f"• 1Y Return: {w_1y_n:.2f}<br>"
        f"• Expense: {w_exp_n:.2f}<br>"
        f"• Risk: {w_risk_n:.2f}</small>",
        unsafe_allow_html=True
    )
    
    # Filter controls in columns
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        cat_filter = st.multiselect("Category Select:", df_funds['category'].unique(), default=df_funds['category'].unique())
    with col_f2:
        risk_filter = st.multiselect("Risk Select:", df_funds['risk_level'].unique(), default=df_funds['risk_level'].unique())
    with col_f3:
        min_rating = st.slider("Minimum Star Rating:", 1, 5, 2)
        
    # Process scoring
    df_scored = df_funds.copy()
    
    # Numerical risk mapping
    df_scored['risk_score'] = df_scored['risk_level'].map(RISK_MAPPING).fillna(3)
    
    # MinMaxScaler logic: (val - min) / (max - min)
    def normalize_col(series, invert=False):
        min_val = series.min()
        max_val = series.max()
        if max_val == min_val:
            return 1.0 if invert else 0.0
        normalized = (series - min_val) / (max_val - min_val)
        return 1.0 - normalized if invert else normalized
        
    df_scored['n_ret_3y'] = normalize_col(df_scored['return_3y'])
    df_scored['n_ret_5y'] = normalize_col(df_scored['return_5y'])
    df_scored['n_ret_1y'] = normalize_col(df_scored['return_1y'])
    df_scored['n_exp'] = normalize_col(df_scored['expense_ratio'], invert=True)
    df_scored['n_risk'] = normalize_col(df_scored['risk_score'], invert=True)
    
    # Scoring Formula
    df_scored['suitability_score'] = (
        w_3y_n * df_scored['n_ret_3y'] +
        w_5y_n * df_scored['n_ret_5y'] +
        w_1y_n * df_scored['n_ret_1y'] +
        w_exp_n * df_scored['n_exp'] +
        w_risk_n * df_scored['n_risk']
    ) * 100.0
    
    # Apply Filters
    df_filtered = df_scored[
        (df_scored['category'].isin(cat_filter)) &
        (df_scored['risk_level'].isin(risk_filter)) &
        (df_scored['rating'] >= min_rating)
    ].sort_values('suitability_score', ascending=False).reset_index(drop=True)
    
    # Display Top 10 Card summary
    st.markdown("#### Suitability Ranking Results")
    
    # Format table for presentation
    df_display = df_filtered[[
        'scheme_code', 'scheme_name', 'category', 'sub_category', 
        'rating', 'risk_level', 'return_3y', 'expense_ratio', 'aum_cr', 'suitability_score'
    ]].copy()
    
    df_display.columns = [
        'Code', 'Scheme Name', 'Category', 'Sub-Category', 
        'Rating (⭐)', 'Risk Level', '3Y Return (%)', 'Expense Ratio (%)', 'AUM (₹ Cr)', 'Score'
    ]
    
    # Render table
    st.dataframe(
        df_display.style.format({
            '3Y Return (%)': '{:.2f}%',
            'Expense Ratio (%)': '{:.2f}%',
            'AUM (₹ Cr)': '₹{:,.1f}',
            'Score': '{:.2f}'
        }).background_gradient(subset=['Score'], cmap='viridis'),
        use_container_width=True,
        hide_index=True
    )
    
    # Download Button
    csv = df_display.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Custom Filtered Funds (CSV)",
        data=csv,
        file_name="suitability_screened_funds.csv",
        mime="text/csv"
    )

# ----------------- 3. PORTFOLIO OPTIMIZER -----------------
elif navigation == "📈 Portfolio Optimizer (MPT)":
    st.markdown("### 📈 Modern Portfolio Theory (MPT) Optimizer")
    st.markdown(
        "Modern Portfolio Theory (by Harry Markowitz) allows investors to optimize the weighting "
        "of their assets to either **maximize expected return** for a given level of risk (Sharpe Ratio) "
        "or **minimize risk** for a given level of return (Minimum Volatility)."
    )
    
    # Multiselect to select funds
    st.markdown("#### Step 1: Select 3 to 6 Mutual Funds for your Portfolio")
    selected_names = st.multiselect(
        "Choose Schemes:",
        df_funds['scheme_name'].tolist(),
        default=df_funds['scheme_name'].iloc[[0, 5, 10, 20]].tolist()
    )
    
    if len(selected_names) < 2:
        st.warning("⚠️ Please select at least 2 mutual funds to run portfolio optimization.")
    else:
        # Extract details
        selected_df = df_funds[df_funds['scheme_name'].isin(selected_names)].reset_index(drop=True)
        
        # User input for risk free rate
        rf_rate = st.sidebar.number_input("Risk Free Rate (India, %)", min_value=1.0, max_value=12.0, value=6.5, step=0.1)
        sim_count = st.sidebar.slider("Monte Carlo Simulations", 500, 5000, 2000, step=500)
        use_live_hist = st.sidebar.checkbox("Use Live NAV History (Requires API connectivity)", value=False)
        
        st.markdown("#### Selected Funds:")
        st.dataframe(
            selected_df[['scheme_code', 'scheme_name', 'category', 'sub_category', 'return_3y', 'expense_ratio', 'risk_level']],
            hide_index=True,
            use_container_width=True
        )
        
        # Run optimization
        with st.spinner("Simulating portfolios & calculating Efficient Frontier..."):
            try:
                opt_result = optimize_portfolio(
                    selected_df, 
                    return_col='return_3y', 
                    risk_free_rate=rf_rate, 
                    num_portfolios=sim_count, 
                    use_live_history=use_live_hist
                )
                
                # Retrieve variables
                sim_df = opt_result['simulations']
                max_sharpe = opt_result['max_sharpe']
                min_vol = opt_result['min_vol']
                data_source = opt_result['data_source']
                expected_rets = opt_result['expected_returns']
                cov = opt_result['cov_matrix']
                
                st.success(f"Portfolios calculated successfully! Data source utilized: **{data_source}**")
                
                # Render results in 2 columns
                opt_col1, opt_col2 = st.columns(2)
                
                with opt_col1:
                    st.markdown("#### Markowitz Efficient Frontier Plot")
                    
                    # Create Scatter plot of simulations
                    fig_ef = go.Figure()
                    
                    # Portfolios scatter
                    fig_ef.add_trace(go.Scatter(
                        x=sim_df['Volatility'],
                        y=sim_df['Return'],
                        mode='markers',
                        marker=dict(
                            size=5,
                            color=sim_df['Sharpe Ratio'],
                            colorscale='Plasma',
                            showscale=True,
                            colorbar=dict(title="Sharpe Ratio")
                        ),
                        name='Simulated Portfolios',
                        hoverinfo='text',
                        hovertext=[f"Return: {r:.2f}%<br>Volatility: {v:.2f}%<br>Sharpe: {s:.2f}" 
                                   for r, v, s in zip(sim_df['Return'], sim_df['Volatility'], sim_df['Sharpe Ratio'])]
                    ))
                    
                    # Highlight Max Sharpe Portfolio
                    fig_ef.add_trace(go.Scatter(
                        x=[max_sharpe['volatility']],
                        y=[max_sharpe['return']],
                        mode='markers',
                        marker=dict(color='yellow', size=14, symbol='star', line=dict(color='black', width=1.5)),
                        name='Max Sharpe Portfolio'
                    ))
                    
                    # Highlight Min Volatility Portfolio
                    fig_ef.add_trace(go.Scatter(
                        x=[min_vol['volatility']],
                        y=[min_vol['return']],
                        mode='markers',
                        marker=dict(color='lightgreen', size=14, symbol='diamond', line=dict(color='black', width=1.5)),
                        name='Min Volatility Portfolio'
                    ))
                    
                    fig_ef.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#e2e8f0'),
                        xaxis=dict(title="Annualized Volatility (Risk %)", showgrid=True, gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.1)'),
                        yaxis=dict(title="Annualized Expected Return (%)", showgrid=True, gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.1)'),
                        margin=dict(t=20, b=20, l=10, r=10),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
                    )
                    st.plotly_chart(fig_ef, use_container_width=True)
                    
                with opt_col2:
                    st.markdown("#### Optimal Portfolio Metrics Comparison")
                    
                    kpi_df = pd.DataFrame({
                        'Metric': ['Expected Return', 'Volatility (Risk)', 'Sharpe Ratio'],
                        'Maximum Sharpe Portfolio': [f"{max_sharpe['return']:.2f}%", f"{max_sharpe['volatility']:.2f}%", f"{max_sharpe['sharpe']:.2f}"],
                        'Minimum Volatility Portfolio': [f"{min_vol['return']:.2f}%", f"{min_vol['volatility']:.2f}%", f"{min_vol['sharpe']:.2f}"]
                    })
                    st.table(kpi_df.set_index('Metric'))
                    
                    # Display allocations side-by-side
                    st.markdown("#### Asset Allocation Weight Comparison")
                    
                    alloc_df = pd.DataFrame({
                        'Scheme': selected_df['scheme_name'].tolist(),
                        'Max Sharpe Weight (%)': max_sharpe['weights'] * 100.0,
                        'Min Vol Weight (%)': min_vol['weights'] * 100.0
                    })
                    
                    # Allocation chart
                    alloc_melt = pd.melt(alloc_df, id_vars=['Scheme'], value_vars=['Max Sharpe Weight (%)', 'Min Vol Weight (%)'],
                                         var_name='Strategy', value_name='Weight')
                    
                    fig_alloc = px.bar(
                        alloc_melt,
                        x='Scheme',
                        y='Weight',
                        color='Strategy',
                        barmode='group',
                        color_discrete_sequence=['#fbbf24', '#34d399'],
                        labels={'Weight': 'Allocation Weight (%)'}
                    )
                    fig_alloc.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#e2e8f0'),
                        xaxis=dict(showgrid=False, linecolor='rgba(255,255,255,0.1)'),
                        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.1)'),
                        margin=dict(t=20, b=20, l=10, r=10),
                        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5)
                    )
                    st.plotly_chart(fig_alloc, use_container_width=True)
                    
            except Exception as ex:
                st.error(f"Optimization calculations failed: {ex}")
                st.exception(ex)

# ----------------- 4. ML FUND CLUSTERING -----------------
elif navigation == "🤖 ML Fund Clustering":
    st.markdown("### 🤖 K-Means Mutual Fund Clustering (Machine Learning)")
    st.markdown(
        "Using K-Means, we group similar mutual funds into distinct clusters based on their "
        "historical 3-Year Return, Risk Level (numerical), and Expense Ratio. This helps "
        "uncover the structural traits of different investment classes."
    )
    
    # Cluster configuration
    k_clusters = st.sidebar.slider("Number of Clusters (K):", 2, 6, 4)
    
    with st.spinner("Running K-Means algorithm..."):
        df_clustered, names, profiles_df = perform_clustering(df_funds, n_clusters=k_clusters)
        
    st.success("K-Means clustering completed! Funds mapped to distinct investment styles.")
    
    # Columns for visual and summary
    clust_col1, clust_col2 = st.columns([3, 2])
    
    with clust_col1:
        st.markdown("#### Cluster Visualization (Return vs Volatility vs Expense)")
        
        # Determine 2D vs 3D plot
        plot_dimension = st.radio("Plot Type:", ["2D Scatter", "3D Scatter"], horizontal=True)
        
        if plot_dimension == "2D Scatter":
            fig_clust = px.scatter(
                df_clustered,
                x='expense_ratio',
                y='return_3y',
                color='cluster_name',
                size='aum_cr',
                hover_name='scheme_name',
                hover_data=['category', 'risk_level', 'rating'],
                color_discrete_sequence=px.colors.qualitative.Vivid,
                labels={'expense_ratio': 'Expense Ratio (%)', 'return_3y': '3-Year Return (%)', 'cluster_name': 'Investment Cluster'}
            )
        else: # 3D Scatter
            # Map risk level to numerical value for 3D plot coordinate
            df_clustered['risk_val'] = df_clustered['risk_level'].map(RISK_MAPPING)
            
            fig_clust = px.scatter_3d(
                df_clustered,
                x='expense_ratio',
                y='risk_val',
                z='return_3y',
                color='cluster_name',
                size='aum_cr',
                hover_name='scheme_name',
                hover_data=['category', 'rating'],
                color_discrete_sequence=px.colors.qualitative.Vivid,
                labels={'expense_ratio': 'Expense (%)', 'risk_val': 'Risk Score (1-6)', 'return_3y': '3Y Return (%)', 'cluster_name': 'Cluster'}
            )
            fig_clust.update_layout(scene=dict(
                xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)", showbackground=False),
                yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)", showbackground=False),
                zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)", showbackground=False)
            ))
            
        fig_clust.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            margin=dict(t=10, b=10, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig_clust, use_container_width=True)
        
    with clust_col2:
        st.markdown("#### Investment Cluster Profiles")
        
        # Display profile details
        for c_id, c_name in names.items():
            profile_row = profiles_df[profiles_df['cluster'] == c_id].iloc[0]
            
            st.markdown(f"""
            <div style="background-color: rgba(30, 41, 59, 0.4); border-left: 5px solid #6366f1; border-radius: 6px; padding: 12px 18px; margin-bottom: 12px;">
                <h5 style="margin-top: 0px; margin-bottom: 5px; color: white;">{c_name}</h5>
                <p style="margin-bottom: 0px; font-size: 0.88rem; color: #94a3b8;">
                    <b>Total Schemes:</b> {int(profile_row['size'])} &nbsp;|&nbsp; 
                    <b>Avg. 3Y Return:</b> {profile_row['avg_return']:.2f}%<br>
                    <b>Avg. Expense Ratio:</b> {profile_row['avg_expense']:.2f}% &nbsp;|&nbsp; 
                    <b>Avg. Risk Class:</b> {profile_row['avg_risk']:.1f}/6.0
                </p>
            </div>
            """, unsafe_allow_html=True)
            
    # List funds by cluster in collapsible expander
    st.markdown("<br>#### Mutual Funds Categorized by Cluster Label", unsafe_allow_html=True)
    for c_id, c_name in names.items():
        with st.expander(f"📂 Schemes in Cluster: {c_name}"):
            sub_df = df_clustered[df_clustered['cluster'] == c_id][[
                'scheme_code', 'scheme_name', 'category', 'sub_category', 'return_3y', 'expense_ratio', 'risk_level', 'rating'
            ]].reset_index(drop=True)
            st.dataframe(sub_df, use_container_width=True, hide_index=True)

# ----------------- 5. NAV FORECASTER -----------------
elif navigation == "🔮 NAV Time-Series Forecast":
    st.markdown("### 🔮 Net Asset Value (NAV) Time-Series Forecasting")
    st.markdown(
        "Select a mutual fund scheme from the dropdown. The app will fetch its historical daily NAV "
        "data via the `mfapi.in` API and fit a **Holt's Exponential Smoothing (Double ETS)** model with a damped trend "
        "to forecast the NAV for the next 90 business days."
    )
    
    # Scheme selector dropdown
    selected_scheme_name = st.selectbox("Search and Select Scheme:", df_funds['scheme_name'].tolist())
    selected_row = df_funds[df_funds['scheme_name'] == selected_scheme_name].iloc[0]
    scheme_code = selected_row['scheme_code']
    
    # Configure forecasting days
    forecast_days = st.sidebar.slider("Forecast Period (Business Days):", 10, 120, 60, step=10)
    conf_level = st.sidebar.selectbox("Confidence Level:", [0.90, 0.95], index=1)
    
    # Execute loading and forecast
    with st.spinner(f"Fetching NAV history for {selected_scheme_name}..."):
        # Fetch data (limit to 1 year of history to prevent visual clutter and keep API call fast)
        df_nav, s_name = fetch_historical_nav(scheme_code, limit_days=365)
        
    if df_nav.empty or len(df_nav) < 30:
        st.error(
            "❌ Could not fetch sufficient NAV history from the API. "
            "This can happen due to API connectivity limits or temporary AMFI outages. Please try again later."
        )
    else:
        st.success(f"Loaded {len(df_nav)} NAV history points for scheme: **{s_name}**.")
        
        # Display mini KPI summary of recent NAV
        latest_nav_val = df_nav['nav'].iloc[-1]
        latest_date = df_nav['date'].iloc[-1].strftime('%d-%m-%Y')
        nav_1yr_ago = df_nav['nav'].iloc[0]
        abs_growth = latest_nav_val - nav_1yr_ago
        pct_growth = (abs_growth / nav_1yr_ago) * 100.0
        
        stat_col1, stat_col2, stat_col3 = st.columns(3)
        with stat_col1:
            st.metric("Latest NAV", f"₹{latest_nav_val:.4f}", f"As of {latest_date}")
        with stat_col2:
            st.metric("1-Year NAV Range", f"₹{df_nav['nav'].min():.2f} - ₹{df_nav['nav'].max():.2f}")
        with stat_col3:
            st.metric("Absolute Growth (1Y)", f"₹{abs_growth:.4f}", f"+{pct_growth:.2f}% vs Year Start")
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Run forecasting
        with st.spinner("Fitting Exponential Smoothing model and generating forecast bounds..."):
            try:
                results = forecast_nav(df_nav, forecast_steps=forecast_days, confidence_level=conf_level)
                
                df_history = results['history']
                df_forecast = results['forecast']
                metrics = results['metrics']
                
                # Render plot and metrics
                fore_col1, fore_col2 = st.columns([3, 1])
                
                with fore_col1:
                    st.markdown("#### Historical NAV and Future Predictions")
                    
                    fig_fore = go.Figure()
                    
                    # 1. Historical NAV line
                    fig_fore.add_trace(go.Scatter(
                        x=df_history['date'],
                        y=df_history['nav'],
                        mode='lines',
                        line=dict(color='#818cf8', width=2),
                        name='Historical NAV'
                    ))
                    
                    # 2. Forecasted NAV line
                    fig_fore.add_trace(go.Scatter(
                        x=df_forecast['date'],
                        y=df_forecast['forecast_nav'],
                        mode='lines',
                        line=dict(color='#fbbf24', width=2.5, dash='dash'),
                        name=f'Forecasted NAV ({forecast_days} Days)'
                    ))
                    
                    # 3. Confidence Interval Upper Bound
                    fig_fore.add_trace(go.Scatter(
                        x=df_forecast['date'],
                        y=df_forecast['upper_bound'],
                        mode='lines',
                        line=dict(width=0),
                        showlegend=False,
                        name='Upper Bound'
                    ))
                    
                    # 4. Confidence Interval Lower Bound (filled area)
                    fig_fore.add_trace(go.Scatter(
                        x=df_forecast['date'],
                        y=df_forecast['lower_bound'],
                        mode='lines',
                        line=dict(width=0),
                        fill='tonexty',
                        fillcolor='rgba(251, 191, 36, 0.12)',
                        showlegend=True,
                        name=f'{int(conf_level*100)}% Confidence Interval'
                    ))
                    
                    fig_fore.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#e2e8f0'),
                        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.1)'),
                        yaxis=dict(title="NAV Value (₹)", showgrid=True, gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.1)'),
                        margin=dict(t=10, b=10, l=10, r=10),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
                    )
                    st.plotly_chart(fig_fore, use_container_width=True)
                    
                with fore_col2:
                    st.markdown("#### Model Training Performance")
                    
                    # Display metrics in standard cards
                    st.markdown(f"""
                    <div style="background-color: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255, 255, 255, 0.05); border-radius: 8px; padding: 16px; margin-bottom: 12px;">
                        <span style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase;">Algorithm Fit</span>
                        <h4 style="margin: 5px 0px; color: white;">Holt Double ETS</h4>
                        <span style="font-size: 0.75rem; color: #6366f1;">Additive + Damped Trend</span>
                    </div>
                    
                    <div style="background-color: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255, 255, 255, 0.05); border-radius: 8px; padding: 16px; margin-bottom: 12px;">
                        <span style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase;">RMSE (Root Mean Sq Error)</span>
                        <h4 style="margin: 5px 0px; color: white;">{metrics['rmse']}</h4>
                        <span style="font-size: 0.75rem; color: #94a3b8;">Average deviation in ₹</span>
                    </div>
                    
                    <div style="background-color: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255, 255, 255, 0.05); border-radius: 8px; padding: 16px; margin-bottom: 12px;">
                        <span style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase;">MAPE (Mean Abs % Error)</span>
                        <h4 style="margin: 5px 0px; color: white;">{metrics['mape']:.3f}%</h4>
                        <span style="font-size: 0.75rem; color: #34d399;">Excellent fit (<1% is optimal)</span>
                    </div>
                    
                    <div style="background-color: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255, 255, 255, 0.05); border-radius: 8px; padding: 16px; margin-bottom: 12px;">
                        <span style="font-size: 0.8rem; color: #94a3b8; text-transform: uppercase;">Akaike Info Criterion (AIC)</span>
                        <h4 style="margin: 5px 0px; color: white;">{metrics['aic']}</h4>
                        <span style="font-size: 0.75rem; color: #94a3b8;">Model likelihood score</span>
                    </div>
                    """, unsafe_allow_html=True)
                    
            except Exception as e_fore:
                st.error(f"Fitting forecast failed: {e_fore}")
                st.exception(e_fore)
