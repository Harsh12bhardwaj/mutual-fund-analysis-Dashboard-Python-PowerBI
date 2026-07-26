import json
import os

notebook_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mutual_fund_analysis.ipynb")

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# 📊 Mutual Fund Analysis, Clustering & Portfolio Optimization\n",
    "\n",
    "Welcome to the Mutual Fund analysis notebook! This document walks through a complete end-to-end data science and financial engineering pipeline. \n",
    "\n",
    "### 🧠 Project Goal:\n",
    "To analyze, rank, cluster, and optimize mutual fund allocations using machine learning (K-Means) and financial theory (Modern Portfolio Theory / Markowitz Efficient Frontier) in Python.\n",
    "\n",
    "### 🛠️ Key Libraries Used:\n",
    "- **Pandas & NumPy** for data manipulation\n",
    "- **Scikit-Learn** for K-Means clustering & feature scaling\n",
    "- **Statsmodels** for time-series forecasting\n",
    "- **Plotly** for interactive visualization"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Environment Setup & Data Loading\n",
    "First, we import the required libraries and load our curated dataset containing 60 major mutual fund schemes across categories (Equity, Hybrid, Index, Debt)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import plotly.express as px\n",
    "import plotly.graph_objects as go\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.cluster import KMeans\n",
    "\n",
    "# Load the generated mutual fund dataset\n",
    "df = pd.read_csv('data/mutual_funds.csv')\n",
    "print(f\"Loaded {len(df)} schemes successfully.\")\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Exploratory Data Analysis (EDA)\n",
    "Let's inspect the distribution of mutual funds by category, and evaluate the correlation between returns, expenses, and asset sizes."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Summary statistics\n",
    "print(df.groupby('category')[['return_3y', 'expense_ratio', 'aum_cr']].mean())\n",
    "\n",
    "# Visualize 3-Year Return Distributions across categories\n",
    "fig = px.box(df, x='category', y='return_3y', points=\"all\", title=\"3-Year Return Distribution by Category\")\n",
    "fig.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Dynamic MinMaxScaler-Based Scoring\n",
    "We score funds dynamically based on: High Return (1Y, 3Y, 5Y), Low Expense Ratio, and Low Risk.\n",
    "The weights are configurable. We scale features into a `[0, 1]` range before combining them."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Define weights (must sum to 1)\n",
    "weights = {\n",
    "    'return_3y': 0.40,\n",
    "    'return_5y': 0.20,\n",
    "    'return_1y': 0.10,\n",
    "    'expense_ratio': 0.15,\n",
    "    'risk_level': 0.15\n",
    "}\n",
    "\n",
    "# Map risk levels\n",
    "risk_map = {\"Low\": 1, \"Low to Moderate\": 2, \"Moderate\": 3, \"Moderate to High\": 4, \"High\": 5, \"Very High\": 6}\n",
    "df['risk_score'] = df['risk_level'].map(risk_map)\n",
    "\n",
    "# Standard MinMax normalization\n",
    "def norm(s, invert=False):\n",
    "    if s.max() == s.min(): return s.apply(lambda x: 0.0)\n",
    "    n_s = (s - s.min()) / (s.max() - s.min())\n",
    "    return 1.0 - n_s if invert else n_s\n",
    "\n",
    "df_scored = df.copy()\n",
    "df_scored['n_ret_3y'] = norm(df_scored['return_3y'])\n",
    "df_scored['n_ret_5y'] = norm(df_scored['return_5y'])\n",
    "df_scored['n_ret_1y'] = norm(df_scored['return_1y'])\n",
    "df_scored['n_exp'] = norm(df_scored['expense_ratio'], invert=True)\n",
    "df_scored['n_risk'] = norm(df_scored['risk_score'], invert=True)\n",
    "\n",
    "# Calculate final Suitability Score\n",
    "df_scored['score'] = (\n",
    "    weights['return_3y'] * df_scored['n_ret_3y'] +\n",
    "    weights['return_5y'] * df_scored['n_ret_5y'] +\n",
    "    weights['return_1y'] * df_scored['n_ret_1y'] +\n",
    "    weights['expense_ratio'] * df_scored['n_exp'] +\n",
    "    weights['risk_level'] * df_scored['n_risk']\n",
    ") * 100.0\n",
    "\n",
    "# Display Top 10 suitable funds\n",
    "df_scored.sort_values('score', ascending=False)[['scheme_name', 'category', 'return_3y', 'expense_ratio', 'risk_level', 'score']].head(10)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Unsupervised Machine Learning: K-Means Clustering\n",
    "We categorize funds into investment clusters based on 3-Year Return, Risk Score, and Expense Ratio using `KMeans`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Select features and standardize\n",
    "features = ['return_3y', 'risk_score', 'expense_ratio']\n",
    "X = df_scored[features].values\n",
    "scaler = StandardScaler()\n",
    "X_scaled = scaler.fit_transform(X)\n",
    "\n",
    "# Run KMeans\n",
    "kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)\n",
    "df_scored['cluster'] = kmeans.fit_predict(X_scaled)\n",
    "\n",
    "# Group centroids\n",
    "centroids = df_scored.groupby('cluster')[features].mean()\n",
    "print(\"Cluster Centroids:\")\n",
    "print(centroids)\n",
    "\n",
    "# 2D Plotly Visualization\n",
    "fig_clust = px.scatter(\n",
    "    df_scored, x='expense_ratio', y='return_3y', color=df_scored['cluster'].astype(str),\n",
    "    size='aum_cr', hover_name='scheme_name', title='K-Means Mutual Fund Clusters'\n",
    ")\n",
    "fig_clust.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Modern Portfolio Theory (Markowitz Efficient Frontier)\n",
    "Let's select 4 diversified mutual funds and perform a Monte Carlo simulation of 2,000 portfolios to find the **Max Sharpe Ratio** and **Min Volatility** asset allocations."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Import optimizer functions\n",
    "from src.portfolio_optimizer import optimize_portfolio, calculate_portfolio_metrics\n",
    "\n",
    "# Select 4 diverse schemes (HDFC Large Cap, Nippon Small Cap, Axis Midcap, SBI Liquid)\n",
    "sample_schemes = df[df['scheme_name'].isin([\n",
    "    'HDFC Top 100 Fund', \n",
    "    'Nippon India Small Cap Fund', \n",
    "    'Axis Midcap Fund',\n",
    "    'SBI Liquid Fund'\n",
    "])]\n",
    "\n",
    "opt_res = optimize_portfolio(sample_schemes, return_col='return_3y', num_portfolios=2000, use_live_history=False)\n",
    "\n",
    "print(\"Max Sharpe Allocation:\")\n",
    "for name, weight in zip(sample_schemes['scheme_name'], opt_res['max_sharpe']['weights']):\n",
    "    print(f\" - {name}: {weight*100:.2f}%\")\n",
    "print(f\"Expected Return: {opt_res['max_sharpe']['return']:.2f}% | Volatility: {opt_res['max_sharpe']['volatility']:.2f}%\")\n",
    "\n",
    "# Plot the simulations\n",
    "sim_df = opt_res['simulations']\n",
    "fig_ef = px.scatter(sim_df, x='Volatility', y='Return', color='Sharpe Ratio', title='Efficient Frontier (Monte Carlo)')\n",
    "fig_ef.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Time-Series Forecasting: Net Asset Value (NAV)\n",
    "We model historical NAV values using Holt's Linear Trend model (Double Exponential Smoothing with damped trend) from statsmodels to forecast future values."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "from src.forecaster import forecast_nav\n",
    "from src.data_loader import fetch_historical_nav\n",
    "\n",
    "# Fetch real historical NAV for HDFC Top 100 (Code: 119612)\n",
    "df_nav, scheme_name = fetch_historical_nav('119612', limit_days=365)\n",
    "\n",
    "if not df_nav.empty:\n",
    "    forecast_results = forecast_nav(df_nav, forecast_steps=60)\n",
    "    df_fore = forecast_results['forecast']\n",
    "    metrics = forecast_results['metrics']\n",
    "    \n",
    "    print(f\"Forecast performance for {scheme_name}:\")\n",
    "    print(f\" - RMSE: {metrics['rmse']}\")\n",
    "    print(f\" - MAPE: {metrics['mape']:.3f}%\")\n",
    "    \n",
    "    # Plot history + forecast\n",
    "    df_hist = forecast_results['history']\n",
    "    fig_forecast = go.Figure()\n",
    "    fig_forecast.add_trace(go.Scatter(x=df_hist['date'], y=df_hist['nav'], name='Historical NAV'))\n",
    "    fig_forecast.add_trace(go.Scatter(x=df_fore['date'], y=df_fore['forecast_nav'], name='Forecasted NAV', line=dict(dash='dash')))\n",
    "    fig_forecast.update_layout(title=f\"NAV Forecast (Holt Double ETS) - {scheme_name}\")\n",
    "    fig_forecast.show()\n",
    "else:\n",
    "    print(\"Could not fetch live historical data. Ensure active internet connection.\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(notebook_content, f, indent=1)

print(f"Jupyter Notebook generated successfully at {notebook_path}")
