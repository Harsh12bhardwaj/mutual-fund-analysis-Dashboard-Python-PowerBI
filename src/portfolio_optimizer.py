import numpy as np
import pandas as pd
from src.data_loader import fetch_historical_nav

def calculate_portfolio_metrics(weights, expected_returns, cov_matrix, risk_free_rate=6.0):
    """Calculates expected return, volatility, and Sharpe ratio for a portfolio."""
    weights = np.array(weights)
    
    # Portfolio expected return
    portfolio_return = np.sum(expected_returns * weights)
    
    # Portfolio volatility (risk)
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    
    # Sharpe ratio
    sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility if portfolio_volatility > 0 else 0
    
    return portfolio_return, portfolio_volatility, sharpe_ratio

def generate_simulated_cov(selected_funds, return_col='return_3y'):
    """
    Generates a realistic correlation/covariance matrix based on fund categories
    as a fallback when historical API limits are reached.
    """
    n = len(selected_funds)
    returns = selected_funds[return_col].values
    categories = selected_funds['category'].values
    sub_categories = selected_funds['sub_category'].values
    
    # Standard deviations (volatilities) based on category
    vols = []
    for cat, sub in zip(categories, sub_categories):
        if cat == 'Equity':
            if sub == 'Small Cap': vols.append(22.0)
            elif sub == 'Mid Cap': vols.append(18.0)
            else: vols.append(14.0)
        elif cat == 'Hybrid':
            vols.append(10.0)
        elif cat == 'Index':
            vols.append(13.5)
        else: # Debt
            if sub == 'Liquid': vols.append(1.5)
            else: vols.append(4.0)
            
    vols = np.array(vols)
    
    # Build correlation matrix based on financial intuition
    corr_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                corr_matrix[i, j] = 1.0
            else:
                cat_i, cat_j = categories[i], categories[j]
                sub_i, sub_j = sub_categories[i], sub_categories[j]
                
                # Equity to Equity
                if cat_i == 'Equity' and cat_j == 'Equity':
                    if sub_i == sub_j: corr_matrix[i, j] = 0.85
                    else: corr_matrix[i, j] = 0.70
                # Index to Equity
                elif (cat_i == 'Index' and cat_j == 'Equity') or (cat_j == 'Index' and cat_i == 'Equity'):
                    corr_matrix[i, j] = 0.75
                # Debt to Debt
                elif cat_i == 'Debt' and cat_j == 'Debt':
                    corr_matrix[i, j] = 0.50
                # Equity to Debt (Typically very low or negative)
                elif (cat_i == 'Equity' and cat_j == 'Debt') or (cat_j == 'Equity' and cat_i == 'Debt'):
                    corr_matrix[i, j] = 0.05
                # Index to Debt
                elif (cat_i == 'Index' and cat_j == 'Debt') or (cat_j == 'Index' and cat_i == 'Debt'):
                    corr_matrix[i, j] = 0.05
                # Hybrid combinations
                else:
                    corr_matrix[i, j] = 0.40
                    
    # Covariance matrix = Volatilities * Correlations * Volatilities
    cov_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            cov_matrix[i, j] = corr_matrix[i, j] * (vols[i] / 100.0) * (vols[j] / 100.0) * 10000.0 # scale back to %
            
    return returns, cov_matrix

def optimize_portfolio(selected_funds, return_col='return_3y', risk_free_rate=6.0, num_portfolios=2000, use_live_history=True):
    """
    Runs a Monte Carlo simulation of portfolios to find the Efficient Frontier,
    Maximum Sharpe Ratio portfolio, and Minimum Volatility portfolio.
    """
    n = len(selected_funds)
    if n < 2:
        raise ValueError("Please select at least 2 funds for portfolio optimization.")
        
    expected_returns = None
    cov_matrix = None
    historical_navs = {}
    
    # Attempt to use real historical data
    if use_live_history:
        success = True
        dfs = []
        for _, row in selected_funds.iterrows():
            code = str(row['scheme_code'])
            # Fetch last 3 years (approx 1095 days)
            df_nav, name = fetch_historical_nav(code, limit_days=1095)
            if df_nav.empty or len(df_nav) < 100:
                success = False
                break
            
            df_nav = df_nav.set_index('date')[['nav']].rename(columns={'nav': code})
            dfs.append(df_nav)
            historical_navs[code] = df_nav
            
        if success and len(dfs) == n:
            try:
                # Merge NAV datasets
                merged = dfs[0]
                for d in dfs[1:]:
                    merged = merged.join(d, how='inner')
                
                if len(merged) > 50:
                    # Calculate daily returns
                    daily_returns = merged.pct_change().dropna()
                    
                    # Annualized expected returns (using mean of daily returns * 252)
                    # Note: We scale it to percentages
                    expected_returns = daily_returns.mean().values * 252 * 100.0
                    
                    # Annualized covariance matrix
                    cov_matrix = daily_returns.cov().values * 252 * 10000.0 # scale to %^2
                else:
                    use_live_history = False # fallback to simulated
            except Exception as e:
                print(f"Error computing historical return/cov: {e}")
                use_live_history = False
        else:
            use_live_history = False
            
    if not use_live_history or expected_returns is None:
        # Fallback to simulated covariance based on selected column returns
        expected_returns, cov_matrix = generate_simulated_cov(selected_funds, return_col)
        use_live_history = False
        
    # Run Monte Carlo Simulation
    results = np.zeros((3, num_portfolios))
    weights_record = []
    
    # Add equally-weighted portfolio as a reference point
    equal_weights = np.ones(n) / n
    eq_ret, eq_vol, eq_sharpe = calculate_portfolio_metrics(equal_weights, expected_returns, cov_matrix, risk_free_rate)
    results[0, 0] = eq_ret
    results[1, 0] = eq_vol
    results[2, 0] = eq_sharpe
    weights_record.append(equal_weights)
    
    # Generate random weights
    for i in range(1, num_portfolios):
        weights = np.random.random(n)
        weights /= np.sum(weights)  # sum to 1
        
        p_ret, p_vol, p_sharpe = calculate_portfolio_metrics(weights, expected_returns, cov_matrix, risk_free_rate)
        
        results[0, i] = p_ret
        results[1, i] = p_vol
        results[2, i] = p_sharpe
        weights_record.append(weights)
        
    # Convert weights_record to array
    weights_record = np.array(weights_record)
    
    # Identify key portfolios
    # 1. Max Sharpe Ratio Portfolio
    max_sharpe_idx = np.argmax(results[2])
    max_sharpe_ret = results[0, max_sharpe_idx]
    max_sharpe_vol = results[1, max_sharpe_idx]
    max_sharpe_val = results[2, max_sharpe_idx]
    max_sharpe_weights = weights_record[max_sharpe_idx]
    
    # 2. Min Volatility Portfolio
    min_vol_idx = np.argmin(results[1])
    min_vol_ret = results[0, min_vol_idx]
    min_vol_vol = results[1, min_vol_idx]
    min_vol_val = results[2, min_vol_idx]
    min_vol_weights = weights_record[min_vol_idx]
    
    portfolio_simulations = pd.DataFrame({
        'Return': results[0],
        'Volatility': results[1],
        'Sharpe Ratio': results[2]
    })
    
    return {
        'simulations': portfolio_simulations,
        'weights': weights_record,
        'expected_returns': expected_returns,
        'cov_matrix': cov_matrix,
        'max_sharpe': {
            'return': max_sharpe_ret,
            'volatility': max_sharpe_vol,
            'sharpe': max_sharpe_val,
            'weights': max_sharpe_weights
        },
        'min_vol': {
            'return': min_vol_ret,
            'volatility': min_vol_vol,
            'sharpe': min_vol_val,
            'weights': min_vol_weights
        },
        'data_source': 'Historical NAVs (3-Year API Data)' if use_live_history else f'Historical Performance Data ({return_col})'
    }
