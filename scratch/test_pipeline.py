import sys
import os
import pandas as pd

# Add the root directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import get_mutual_funds, fetch_latest_nav, fetch_historical_nav
from src.portfolio_optimizer import optimize_portfolio
from src.clustering import perform_clustering
from src.forecaster import forecast_nav

def test_data_loader():
    print("🧪 Running Test: Data Loader...")
    df = get_mutual_funds()
    assert not df.empty, "Dataframe should not be empty!"
    assert len(df) >= 60, f"Expected at least 60 funds, got {len(df)}"
    required_cols = {'scheme_code', 'scheme_name', 'category', 'sub_category', 'return_3y', 'expense_ratio', 'risk_level'}
    for col in required_cols:
        assert col in df.columns, f"Missing required column: {col}"
    print("✅ Data Loader Test Passed!")
    return df

def test_clustering(df):
    print("🧪 Running Test: K-Means Clustering...")
    df_clustered, names, profiles_df = perform_clustering(df, n_clusters=4)
    assert 'cluster' in df_clustered.columns, "Cluster column missing!"
    assert 'cluster_name' in df_clustered.columns, "Cluster name column missing!"
    assert len(names) == 4, f"Expected 4 cluster names, got {len(names)}"
    assert len(profiles_df) == 4, f"Expected 4 profiles, got {len(profiles_df)}"
    print("✅ Clustering Test Passed!")

def test_portfolio_optimizer(df):
    print("🧪 Running Test: Portfolio Optimizer...")
    # Select 4 funds
    selected_funds = df.iloc[[0, 5, 10, 15]].copy()
    
    # Run with simulation (use_live_history=False to avoid network dependency in tests)
    result = optimize_portfolio(selected_funds, return_col='return_3y', num_portfolios=500, use_live_history=False)
    
    assert 'simulations' in result, "Simulations missing from results!"
    assert 'max_sharpe' in result, "Max Sharpe results missing!"
    assert 'min_vol' in result, "Min Volatility results missing!"
    
    max_s = result['max_sharpe']
    min_v = result['min_vol']
    
    assert len(max_s['weights']) == 4, "Expected 4 weights for Max Sharpe"
    assert len(min_v['weights']) == 4, "Expected 4 weights for Min Volatility"
    assert abs(sum(max_s['weights']) - 1.0) < 1e-5, "Max Sharpe weights should sum to 1"
    assert abs(sum(min_v['weights']) - 1.0) < 1e-5, "Min Vol weights should sum to 1"
    
    print("✅ Portfolio Optimizer Test Passed!")

def test_forecaster():
    print("🧪 Running Test: Time-Series Forecaster...")
    # Let's create dummy NAV history to verify forecasting
    dates = pd.date_range(start='2025-01-01', periods=100, freq='B')
    # Standard manual walk generation to be safe with numpy
    import numpy as np
    np.random.seed(42)
    nav_values = 100.0 + np.cumsum(np.random.normal(0.1, 0.3, 100))
    
    df_nav = pd.DataFrame({
        'date': dates,
        'nav': nav_values
    })
    
    result = forecast_nav(df_nav, forecast_steps=15)
    
    assert 'history' in result, "History missing from forecast results!"
    assert 'forecast' in result, "Forecast missing from forecast results!"
    assert 'metrics' in result, "Fit metrics missing!"
    
    df_fore = result['forecast']
    assert len(df_fore) == 15, f"Expected 15 forecasted steps, got {len(df_fore)}"
    assert 'forecast_nav' in df_fore.columns, "forecast_nav column missing"
    assert 'lower_bound' in df_fore.columns, "lower_bound column missing"
    assert 'upper_bound' in df_fore.columns, "upper_bound column missing"
    
    print("✅ Time-Series Forecaster Test Passed!")

if __name__ == "__main__":
    print("🚀 Starting Automated Pipeline Verification Tests...\n")
    try:
        df = test_data_loader()
        test_clustering(df)
        test_portfolio_optimizer(df)
        test_forecaster()
        print("\n🎉 ALL PIPELINE TESTS PASSED SUCCESSFULLY! The codebase is stable.")
    except Exception as e:
        print(f"\n❌ PIPELINE TESTS FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
