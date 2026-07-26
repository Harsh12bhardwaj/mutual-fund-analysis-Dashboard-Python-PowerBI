import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Risk mapping to numerical values
RISK_MAPPING = {
    "Low": 1,
    "Low to Moderate": 2,
    "Moderate": 3,
    "Moderate to High": 4,
    "High": 5,
    "Very High": 6
}

def perform_clustering(df, n_clusters=4):
    """
    Performs K-Means clustering on the mutual funds dataset based on
    3-year returns, numerical risk level, and expense ratio.
    """
    # 1. Create a copy of the dataframe
    df_clustered = df.copy()
    
    # 2. Map risk levels to numbers
    df_clustered['risk_score'] = df_clustered['risk_level'].map(RISK_MAPPING).fillna(3)
    
    # 3. Features for clustering
    features = ['return_3y', 'risk_score', 'expense_ratio']
    X = df_clustered[features].values
    
    # 4. Standardize the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 5. Fit K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_clustered['cluster'] = kmeans.fit_predict(X_scaled)
    
    # 6. Profile the clusters to give them human-readable names
    cluster_profiles = []
    
    for cluster_id in range(n_clusters):
        cluster_df = df_clustered[df_clustered['cluster'] == cluster_id]
        
        avg_ret = cluster_df['return_3y'].mean()
        avg_risk = cluster_df['risk_score'].mean()
        avg_exp = cluster_df['expense_ratio'].mean()
        
        cluster_profiles.append({
            'cluster': cluster_id,
            'avg_return': avg_ret,
            'avg_risk': avg_risk,
            'avg_expense': avg_exp,
            'size': len(cluster_df)
        })
        
    profiles_df = pd.DataFrame(cluster_profiles)
    
    # Let's assign descriptive names to clusters based on their characteristics
    # We sort them by expected return and risk to map them
    names = {}
    
    # Categorization logic
    for _, row in profiles_df.iterrows():
        c_id = int(row['cluster'])
        ret = row['avg_return']
        risk = row['avg_risk']
        exp = row['avg_expense']
        
        if risk <= 2.5:
            names[c_id] = "Low Risk / Conservative Debt"
        elif ret >= 23.0 and risk >= 5.0:
            names[c_id] = "High Return / Aggressive Equity"
        elif ret >= 13.0 and exp <= 0.4:
            names[c_id] = "Cost-Efficient Index Funds"
        elif ret >= 12.0 and risk >= 4.0:
            names[c_id] = "Moderate Risk / Balanced Growth"
        else:
            names[c_id] = f"Cluster {c_id} (Mixed Portfolio)"
            
    # Resolve any duplicates or missing naming combinations by sorting by returns
    sorted_profiles = profiles_df.sort_values('avg_return').reset_index(drop=True)
    assigned_names = []
    
    # Basic fallbacks to ensure distinct categories if rule-based classification clashes
    fallback_labels = [
        "Low-Yield Conservative (Debt)",
        "Stable Moderate-Yield (Balanced)",
        "High-Growth Core (Equity)",
        "Aggressive High-Yield (Small Cap/Speculative)"
    ]
    
    for idx, row in sorted_profiles.iterrows():
        c_id = int(row['cluster'])
        # If the name is default "Mixed Portfolio" or we have a clash, use fallback
        curr_name = names.get(c_id)
        if "Mixed" in curr_name or curr_name in assigned_names:
            names[c_id] = fallback_labels[idx]
        assigned_names.append(names[c_id])
        
    # Apply names to dataframe
    df_clustered['cluster_name'] = df_clustered['cluster'].map(names)
    
    return df_clustered, names, profiles_df
