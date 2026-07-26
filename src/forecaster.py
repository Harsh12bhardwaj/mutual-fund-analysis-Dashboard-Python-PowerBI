import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def forecast_nav(df_nav, forecast_steps=90, confidence_level=0.95):
    """
    Fits an Exponential Smoothing model with a trend on historical NAV data,
    forecasts the next N steps, and calculates a financial confidence interval.
    
    Parameters:
    -----------
    df_nav : pd.DataFrame
        DataFrame containing 'date' and 'nav' columns.
    forecast_steps : int
        Number of business days to forecast into the future.
    confidence_level : float
        Confidence level for error margins (default 0.95).
        
    Returns:
    --------
    dict
        Contains historical df, forecasted df (with lower, upper bounds), and model fit metrics.
    """
    if df_nav.empty or len(df_nav) < 30:
        raise ValueError("Insufficient data points for forecasting. Need at least 30 historical records.")
        
    # 1. Prepare data
    df_ts = df_nav.copy()
    df_ts = df_ts.sort_values('date').reset_index(drop=True)
    
    # Set date as index and set frequency to Business days
    df_ts.set_index('date', inplace=True)
    df_ts = df_ts.asfreq('B', method='ffill')  # Forward fill weekends/holidays
    
    series = df_ts['nav']
    
    # 2. Fit Holt's Linear Trend Model (Exponential Smoothing with trend)
    # We use add trend and damp it to prevent unrealistic exponential growth.
    try:
        model = ExponentialSmoothing(
            series, 
            trend='add', 
            damped_trend=True,
            seasonal=None
        )
        model_fit = model.fit()
    except Exception as e:
        # Fallback to standard trend if damped trend fails to converge
        print(f"Damped trend failed: {e}. Falling back to simple trend.")
        model = ExponentialSmoothing(series, trend='add', seasonal=None)
        model_fit = model.fit()
        
    # 3. Forecast
    forecast = model_fit.forecast(forecast_steps)
    
    # Create forecast date index starting from the next business day
    last_date = series.index[-1]
    forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_steps, freq='B')
    
    df_forecast = pd.DataFrame({
        'forecast_nav': forecast.values
    }, index=forecast_dates)
    df_forecast.index.name = 'date'
    df_forecast = df_forecast.reset_index()
    
    # 4. Compute Confidence Intervals based on residuals
    # Residuals = Actual - Fitted
    residuals = model_fit.resid
    std_resid = residuals.std()
    
    # Critical value for normal distribution (Z-score)
    # 95% -> 1.96, 90% -> 1.645
    if confidence_level == 0.95:
        z = 1.96
    elif confidence_level == 0.90:
        z = 1.645
    else:
        z = 1.96
        
    # The uncertainty grows over time (square root of time rule)
    steps = np.arange(1, forecast_steps + 1)
    margin_of_error = z * std_resid * np.sqrt(steps)
    
    df_forecast['lower_bound'] = df_forecast['forecast_nav'] - margin_of_error
    df_forecast['upper_bound'] = df_forecast['forecast_nav'] + margin_of_error
    
    # Ensure lower bound doesn't fall below zero
    df_forecast['lower_bound'] = df_forecast['lower_bound'].clip(lower=0.1)
    
    # Prepare historical data for return
    df_history = series.reset_index()
    
    # Model evaluation metrics
    mape = np.mean(np.abs(residuals / series)) * 100 # Mean Absolute Percentage Error
    rmse = np.sqrt(np.mean(residuals**2))           # Root Mean Squared Error
    
    return {
        'history': df_history,
        'forecast': df_forecast,
        'metrics': {
            'rmse': round(rmse, 4),
            'mape': round(mape, 4),
            'aic': round(model_fit.aic, 2)
        }
    }
