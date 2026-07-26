import os
import pandas as pd
import numpy as np
import requests
from io import StringIO

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CSV_PATH = os.path.join(DATA_DIR, "mutual_funds.csv")

def generate_seed_data():
    """Generates a robust and realistic dataset of top Indian mutual fund schemes."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    # Popular AMC Names
    amcs = ["HDFC", "SBI", "ICICI Prudential", "Nippon India", "Axis", "Mirae Asset", "UTI", "Parag Parikh", "Quant", "Tata", "Kotak"]
    
    # Categories and Sub-categories mapping
    categories = {
        "Equity": ["Large Cap", "Mid Cap", "Small Cap", "Flexi Cap", "Elss"],
        "Debt": ["Liquid", "Corporate Bond", "Dynamic Bond", "Gilt"],
        "Hybrid": ["Aggressive Hybrid", "Balanced Advantage", "Multi Asset Allocation"],
        "Index": ["Nifty 50 Index", "Nifty Next 50 Index"]
    }
    
    # Fund Managers
    managers = ["Sankaran Naren", "Rajeev Thakkar", "Anupam Tiwari", "R. Srinivasan", "Shreyash Devalkar", "Harsha Upadhyaya", "Sohini Andani", "Neelesh Surana", "Sandeep Tandon"]
    
    np.random.seed(42)  # For reproducible values
    
    schemes = []
    
    # Let's seed 60 realistic mutual fund schemes
    scheme_codes = [
        # Large Cap
        ("119612", "HDFC Top 100 Fund", "Equity", "Large Cap", "Very High", 14.5, 18.2, 13.8, 1.10, 24000.0, 4, 12.5, "Rahul Baijal"),
        ("103004", "SBI Bluechip Fund", "Equity", "Large Cap", "Very High", 13.8, 16.5, 12.9, 0.85, 38000.0, 3, 14.0, "Sohini Andani"),
        ("120716", "ICICI Prudential Bluechip Fund", "Equity", "Large Cap", "Very High", 15.2, 19.1, 14.2, 0.90, 41000.0, 5, 13.5, "Anish Tawakley"),
        ("112090", "Mirae Asset Large Cap Fund", "Equity", "Large Cap", "Very High", 13.5, 17.0, 13.1, 0.55, 34000.0, 4, 11.0, "Gaurav Misra"),
        ("100346", "Axis Bluechip Fund", "Equity", "Large Cap", "Very High", 9.5, 12.1, 11.2, 0.62, 28000.0, 2, 10.5, "N.S. Gopalkrishnan"),
        
        # Small Cap
        ("118671", "Nippon India Small Cap Fund", "Equity", "Small Cap", "Very High", 28.5, 34.2, 24.5, 0.72, 45000.0, 5, 11.2, "Samir Rachh"),
        ("125497", "HDFC Small Cap Fund", "Equity", "Small Cap", "Very High", 24.1, 29.8, 20.2, 0.82, 22000.0, 4, 10.8, "Chirag Setalvad"),
        ("119598", "SBI Small Cap Fund", "Equity", "Small Cap", "Very High", 21.3, 26.4, 21.8, 0.69, 20000.0, 4, 12.2, "R. Srinivasan"),
        ("148464", "Axis Small Cap Fund", "Equity", "Small Cap", "Very High", 19.8, 24.5, 19.5, 0.53, 18000.0, 4, 9.8, "Mayank Hyatt"),
        ("145322", "Quant Small Cap Fund", "Equity", "Small Cap", "Very High", 35.2, 40.5, 29.2, 0.77, 15000.0, 5, 8.5, "Sandeep Tandon"),
        
        # Mid Cap
        ("119775", "HDFC Mid-Cap Opportunities Fund", "Equity", "Mid Cap", "Very High", 22.4, 27.2, 18.9, 0.87, 52000.0, 5, 13.0, "Chirag Setalvad"),
        ("103021", "SBI Magnum Midcap Fund", "Equity", "Mid Cap", "Very High", 20.1, 25.4, 18.1, 0.95, 13000.0, 4, 11.5, "Bhavin Vithlani"),
        ("148918", "Axis Midcap Fund", "Equity", "Mid Cap", "Very High", 16.5, 21.0, 16.8, 0.54, 21000.0, 3, 10.2, "Shreyash Devalkar"),
        ("112211", "Mirae Asset Midcap Fund", "Equity", "Mid Cap", "Very High", 19.5, 24.8, 17.5, 0.61, 12000.0, 4, 8.2, "Ankit Jain"),
        ("120586", "Kotak Emerging Equity Fund", "Equity", "Mid Cap", "Very High", 21.0, 26.1, 19.2, 0.45, 36000.0, 4, 12.8, "Pankaj Tibrewal"),
        
        # Flexi Cap & ELSS
        ("122639", "Parag Parikh Flexi Cap Fund", "Equity", "Flexi Cap", "Very High", 21.5, 23.4, 20.8, 0.62, 54000.0, 5, 10.5, "Rajeev Thakkar"),
        ("145115", "Quant Active Fund", "Equity", "Flexi Cap", "Very High", 24.8, 29.5, 23.2, 0.75, 9500.0, 4, 9.0, "Sandeep Tandon"),
        ("102143", "UTI Flexi Cap Fund", "Equity", "Flexi Cap", "Very High", 11.2, 13.5, 12.8, 0.92, 25000.0, 3, 12.0, "Ajay Tyagi"),
        ("119819", "HDFC ELSS Tax saver", "Equity", "ELSS", "Very High", 16.2, 20.1, 14.5, 1.20, 11000.0, 3, 15.0, "Roshi Jain"),
        ("103173", "SBI Long Term Equity Fund", "Equity", "ELSS", "Very High", 18.5, 22.3, 15.2, 0.98, 16000.0, 4, 18.2, "Dinesh Balachandran"),
        
        # Index Funds
        ("120684", "UTI Nifty 50 Index Fund", "Index", "Nifty 50 Index", "Very High", 12.8, 14.5, 13.2, 0.18, 14000.0, 4, 8.5, "Sharwan Kumar Goyal"),
        ("119697", "HDFC Index Fund Nifty 50 Plan", "Index", "Nifty 50 Index", "Very High", 12.7, 14.4, 13.1, 0.20, 11000.0, 4, 11.2, "Nirman Morakhia"),
        ("103135", "SBI Nifty Index Fund", "Index", "Nifty 50 Index", "Very High", 12.6, 14.3, 13.0, 0.17, 6500.0, 3, 10.0, "Harsh Sethi"),
        ("120687", "UTI Nifty Next 50 Index Fund", "Index", "Nifty Next 50 Index", "Very High", 15.5, 17.8, 12.8, 0.32, 4200.0, 3, 6.5, "Sharwan Kumar Goyal"),
        
        # Hybrid
        ("103003", "SBI Equity Hybrid Fund", "Hybrid", "Aggressive Hybrid", "Very High", 13.2, 14.8, 12.5, 0.82, 59000.0, 3, 15.5, "R. Srinivasan"),
        ("119800", "HDFC Balanced Advantage Fund", "Hybrid", "Balanced Advantage", "Very High", 18.2, 19.5, 15.1, 0.78, 76000.0, 5, 20.0, "Gopal Agrawal"),
        ("120244", "ICICI Prudential Balanced Advantage Fund", "Hybrid", "Balanced Advantage", "High", 14.1, 15.2, 12.9, 0.90, 48000.0, 4, 14.2, "Sankaran Naren"),
        ("100257", "Axis Balanced Advantage Fund", "Hybrid", "Balanced Advantage", "High", 11.8, 12.5, 11.0, 0.72, 8500.0, 3, 6.2, "Anupam Tiwari"),
        ("128830", "ICICI Prudential Multi Asset Allocation Fund", "Hybrid", "Multi Asset Allocation", "High", 19.5, 21.2, 16.8, 0.85, 32000.0, 5, 18.0, "Sankaran Naren"),
        ("141830", "SBI Multi Asset Allocation Fund", "Hybrid", "Multi Asset Allocation", "High", 15.2, 16.8, 13.5, 0.79, 12000.0, 4, 9.5, "Gaurav Mehta"),
        
        # Debt Funds
        ("119561", "HDFC Liquid Fund", "Debt", "Liquid", "Low to Moderate", 6.8, 5.8, 5.5, 0.20, 52000.0, 4, 18.0, "Anupam Joshi"),
        ("102919", "SBI Liquid Fund", "Debt", "Liquid", "Low to Moderate", 6.7, 5.7, 5.4, 0.18, 62000.0, 4, 19.5, "Sandesh Ghogle"),
        ("120539", "ICICI Prudential Liquid Fund", "Debt", "Liquid", "Low to Moderate", 6.8, 5.8, 5.5, 0.22, 45000.0, 4, 17.8, "Ritesh Lunawat"),
        ("119741", "HDFC Corporate Bond Fund", "Debt", "Corporate Bond", "Moderate", 7.5, 6.8, 7.2, 0.35, 26000.0, 4, 12.2, "Anupam Joshi"),
        ("103099", "SBI Corporate Bond Fund", "Debt", "Corporate Bond", "Moderate", 7.3, 6.5, 6.9, 0.32, 18000.0, 3, 11.0, "Rajeev Radhakrishnan"),
        ("120505", "ICICI Prudential Corporate Bond Fund", "Debt", "Corporate Bond", "Moderate", 7.6, 6.9, 7.3, 0.33, 22000.0, 4, 13.5, "Anuj Tagra"),
        ("119550", "HDFC Gilt Fund", "Debt", "Gilt", "Moderate to High", 8.2, 6.2, 7.8, 0.45, 2800.0, 3, 14.5, "Anil Bamboli"),
        ("102967", "SBI Gilt Fund", "Debt", "Gilt", "Moderate to High", 7.9, 6.0, 7.5, 0.42, 4200.0, 4, 15.0, "Rajeev Radhakrishnan"),
        ("119777", "HDFC Dynamic Debt Fund", "Debt", "Dynamic Bond", "Moderate to High", 8.0, 7.1, 7.5, 0.60, 1900.0, 3, 16.0, "Anil Bamboli")
    ]
    
    # We will expand the list by generating randomized variations of the codes to reach ~60 funds
    existing_codes = {sc[0] for sc in scheme_codes}
    
    # Create the initial list
    for sc in scheme_codes:
        schemes.append({
            "scheme_code": sc[0],
            "scheme_name": sc[1],
            "category": sc[2],
            "sub_category": sc[3],
            "risk_level": sc[4],
            "return_1y": sc[5],
            "return_3y": sc[6],
            "return_5y": sc[7],
            "expense_ratio": sc[8],
            "aum_cr": sc[9],
            "rating": sc[10],
            "fund_age_years": sc[11],
            "fund_manager": sc[12]
        })
        
    # Generate 21 more schemes programmatically to hit exactly 60
    while len(schemes) < 60:
        amc = np.random.choice(amcs)
        cat = np.random.choice(list(categories.keys()))
        sub_cat = np.random.choice(categories[cat])
        
        # Determine risk and manager
        if cat == "Equity":
            if sub_cat == "Small Cap":
                risk = "Very High"
                ret_1y = np.random.normal(25.0, 5.0)
                ret_3y = np.random.normal(30.0, 4.0)
                ret_5y = np.random.normal(21.0, 3.0)
                exp = np.random.uniform(0.5, 1.2)
            elif sub_cat == "Mid Cap":
                risk = "Very High"
                ret_1y = np.random.normal(20.0, 4.0)
                ret_3y = np.random.normal(24.0, 3.0)
                ret_5y = np.random.normal(18.0, 2.5)
                exp = np.random.uniform(0.4, 1.1)
            else:
                risk = "Very High"
                ret_1y = np.random.normal(14.0, 3.0)
                ret_3y = np.random.normal(17.0, 2.0)
                ret_5y = np.random.normal(13.5, 1.5)
                exp = np.random.uniform(0.5, 1.5)
        elif cat == "Hybrid":
            risk = np.random.choice(["High", "Very High"])
            ret_1y = np.random.normal(13.0, 2.5)
            ret_3y = np.random.normal(15.0, 2.0)
            ret_5y = np.random.normal(12.5, 1.5)
            exp = np.random.uniform(0.6, 1.3)
        elif cat == "Index":
            risk = "Very High"
            ret_1y = np.random.normal(12.5, 1.0)
            ret_3y = np.random.normal(14.2, 0.5)
            ret_5y = np.random.normal(13.0, 0.4)
            exp = np.random.uniform(0.1, 0.4)
        else: # Debt
            if sub_cat == "Liquid":
                risk = "Low to Moderate"
                ret_1y = np.random.normal(6.7, 0.3)
                ret_3y = np.random.normal(5.7, 0.2)
                ret_5y = np.random.normal(5.5, 0.2)
                exp = np.random.uniform(0.15, 0.3)
            else:
                risk = np.random.choice(["Moderate", "Moderate to High"])
                ret_1y = np.random.normal(7.8, 0.6)
                ret_3y = np.random.normal(6.5, 0.5)
                ret_5y = np.random.normal(7.2, 0.4)
                exp = np.random.uniform(0.3, 0.7)
                
        code = str(np.random.randint(100000, 160000))
        if code in existing_codes:
            continue
            
        existing_codes.add(code)
        
        name = f"{amc} {sub_cat} Fund"
        if sub_cat in ["Nifty 50 Index", "Nifty Next 50 Index"]:
            name = f"{amc} {sub_cat} Plan"
            
        # Ensure no duplicates in names
        if any(s["scheme_name"] == name for s in schemes):
            continue
            
        schemes.append({
            "scheme_code": code,
            "scheme_name": name,
            "category": cat,
            "sub_category": sub_cat,
            "risk_level": risk,
            "return_1y": round(max(1.0, ret_1y), 2),
            "return_3y": round(max(1.0, ret_3y), 2),
            "return_5y": round(max(1.0, ret_5y), 2),
            "expense_ratio": round(max(0.05, exp), 2),
            "aum_cr": round(np.random.uniform(500, 35000), 1),
            "rating": int(np.random.choice([2, 3, 4, 5], p=[0.1, 0.4, 0.4, 0.1])),
            "fund_age_years": round(np.random.uniform(4.0, 15.0), 1),
            "fund_manager": np.random.choice(managers)
        })
        
    df = pd.DataFrame(schemes)
    df.to_csv(CSV_PATH, index=False)
    print(f"Generated {len(df)} mutual funds and saved to {CSV_PATH}")
    return df

def get_mutual_funds():
    """Loads mutual funds dataset. Generates it if it doesn't exist."""
    if not os.path.exists(CSV_PATH):
        return generate_seed_data()
    return pd.read_csv(CSV_PATH)

def fetch_latest_nav(scheme_code):
    """Fetches the latest NAV for a specific scheme from mfapi.in API."""
    url = f"https://api.mfapi.in/mf/{scheme_code}/latest"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            if 'data' in data and len(data['data']) > 0:
                return float(data['data'][0]['nav']), data['data'][0]['date']
    except Exception as e:
        print(f"Error fetching NAV for {scheme_code}: {e}")
    return None, None

def fetch_historical_nav(scheme_code, limit_days=None):
    """Fetches historical NAV for a specific scheme from mfapi.in API and returns as a DataFrame."""
    url = f"https://api.mfapi.in/mf/{scheme_code}"
    try:
        response = requests.get(url, timeout=15)
        if response.status_code == 200:
            res_data = response.json()
            if 'data' in res_data and len(res_data['data']) > 0:
                df = pd.DataFrame(res_data['data'])
                df['nav'] = pd.to_numeric(df['nav'])
                df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y')
                df = df.sort_values('date').reset_index(drop=True)
                
                # Fetch scheme info
                meta = res_data.get('meta', {})
                scheme_name = meta.get('scheme_name', 'Unknown Scheme')
                
                if limit_days:
                    # Filter for last N days
                    cutoff_date = df['date'].max() - pd.Timedelta(days=limit_days)
                    df = df[df['date'] >= cutoff_date].reset_index(drop=True)
                return df, scheme_name
    except Exception as e:
        print(f"Error fetching historical NAV for {scheme_code}: {e}")
    return pd.DataFrame(), "Unknown Scheme"

if __name__ == "__main__":
    df = get_mutual_funds()
    print(df.head())
    print("\nColumns:", df.columns)
    print("\nCategories counts:\n", df['category'].value_counts())
