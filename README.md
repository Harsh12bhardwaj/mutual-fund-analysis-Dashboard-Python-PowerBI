# 📊 InvestiSphere: Mutual Fund Analytics & Portfolio Optimizer

**InvestiSphere** is a premium, cloud-deployable Data Science & Financial Engineering portfolio application built using Python. It transforms raw mutual fund datasets and live AMFI APIs into an interactive web dashboard for fund screening, unsupervised machine learning clustering, Modern Portfolio Theory (MPT) asset allocation, and time-series forecasting.

🔗 **Jupyter Notebook**: [mutual_fund_analysis.ipynb](file:///Users/harshbhardwaj/Downloads/mutual-fund-analysis-Dashboard-Python-PowerBI/mutual_fund_analysis.ipynb)  
📂 **Core Code Directory**: [src/](file:///Users/harshbhardwaj/Downloads/mutual-fund-analysis-Dashboard-Python-PowerBI/src/)  
🖥️ **Streamlit App Entrypoint**: [app.py](file:///Users/harshbhardwaj/Downloads/mutual-fund-analysis-Dashboard-Python-PowerBI/app.py)

---

## 🚀 Key Features

### 1. 📊 Market & Scheme Overview (Exploratory Data Analysis)
* Dynamic KPI cards tracking average returns, expense ratios, and asset distributions.
* Interactive Plotly charts mapping Assets Under Management (AUM) by category.
* Performance vs Risk Level box plots showing the correlation between volatility and yield.

### 2. 🔍 Dynamic Suitability Screener
* Interactive sliders to customize weights for **3-Year Return**, **5-Year Return**, **1-Year Return**, **Expense Ratio (lower is better)**, and **Risk Level (lower is better)**.
* Under-the-hood feature normalization using `MinMaxScaler` mapping columns to a unified `[0, 1]` scale.
* Suitability scores computed in real-time with instant sorting and filtering.

### 3. 📈 Modern Portfolio Theory (MPT) Optimizer
* Allocates weights for 3-6 selected mutual funds.
* Runs **Monte Carlo Simulations** (e.g., 2,000 randomized portfolios) to plot the **Markowitz Efficient Frontier**.
* Mathematically solves for the **Maximum Sharpe Ratio** portfolio (maximizing excess return per unit of volatility) and the **Minimum Volatility** portfolio.
* Highlights allocations side-by-side using group bar charts.

### 4. 🤖 Unsupervised Machine Learning (K-Means Clustering)
* Preprocesses and standardizes return, risk, and expense values using `StandardScaler`.
* Runs a **K-Means Clustering** algorithm to segment funds into distinct investment styles (e.g., "High Return / Aggressive Equity", "Low Risk / Conservative Debt", "Cost-Efficient Index Funds").
* Visualizes clusters in interactive **2D and 3D scatter plots** (with colors mapping to cluster profiles).

### 5. 🔮 NAV Time-Series Forecaster
* Fetches historical Net Asset Value (NAV) data directly from the public **AMFI API** (`mfapi.in`).
* Fits a **Holt's Double Exponential Smoothing (ETS) Model** with an additive, damped trend to handle long-term compound growth.
* Forecasts future NAV (e.g., 60-90 business days) with custom **confidence intervals** calculated using standard error of residuals scaled by $\sqrt{t}$ (square-root-of-time volatility scaling).
* Displays model evaluation metrics including **RMSE**, **MAPE**, and **AIC**.

---

## 📐 Mathematical Formulation

### 1. Suitability Score
Let $x_i$ represent the performance parameters of interest. The MinMaxScaler normalized value $z_{ij}$ of parameter $j$ for scheme $i$ is:
$$z_{ij} = \frac{x_{ij} - \min(x_j)}{\max(x_j) - \min(x_j)}$$
For negative metrics (Expense Ratio, Risk Score), the normalized value is inverted:
$$z_{ij} = 1.0 - \frac{x_{ij} - \min(x_j)}{\max(x_j) - \min(x_j)}$$
Given user-defined normalized weights $w_j$ ($\sum w_j = 1.0$), the Suitability Score is:
$$\text{Score}_i = \left( \sum_{j} w_j \cdot z_{ij} \right) \times 100$$

### 2. Modern Portfolio Theory (MPT)
Let $w$ be the vector of asset weights, $R$ the vector of expected returns, and $\Sigma$ the covariance matrix of returns.
* **Portfolio Return**:
  $$E(R_p) = w^T R$$
* **Portfolio Volatility (Risk)**:
  $$\sigma_p = \sqrt{w^T \Sigma w}$$
* **Sharpe Ratio**:
  $$\text{Sharpe} = \frac{E(R_p) - R_f}{\sigma_p}$$
  Where $R_f$ is the risk-free rate (default 6.5% for Indian markets).

### 3. Holt's Double Exponential Smoothing with Damped Trend
The forecasting model updates level $l_t$ and trend $b_t$ with damping factor $\phi \in (0, 1)$:
* **Level**: $l_t = \alpha y_t + (1 - \alpha)(l_{t-1} + \phi b_{t-1})$
* **Trend**: $b_t = \beta(l_t - l_{t-1}) + (1 - \beta)\phi b_{t-1}$
* **Forecast**: $\hat{y}_{t+h|t} = l_t + \sum_{i=1}^{h} \phi^i b_t$

The margin of error for confidence interval at step $h$ is:
$$\text{CI}_h = \pm z_{\text{crit}} \cdot \text{std}(\text{residuals}) \cdot \sqrt{h}$$

---

## 📁 Repository Structure

```
├── app.py                     # Streamlit web app layout & dashboard UI
├── requirements.txt           # Python dependencies
├── mutual_fund_analysis.ipynb # Jupyter Notebook explaining code steps
├── data/
│   └── mutual_funds.csv       # Seed dataset of 60 mutual funds
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Data fetching, cleaning & seeding pipeline
│   ├── portfolio_optimizer.py # Portfolio MPT matrix math & simulations
│   ├── clustering.py          # StandardScaler & KMeans grouping
│   └── forecaster.py          # Holt Double ETS models & forecasting
└── scratch/
    ├── generate_notebook.py   # Notebook builder script
    └── test_pipeline.py       # Automated unit/pipeline testing script
```

---

## 🛠️ Installation & Setup (Local)

1. **Clone the repository:**
   ```bash
   git clone <your-github-repo-url>
   cd mutual-fund-analysis-Dashboard-Python-PowerBI
   ```

2. **Create a virtual environment & install requirements:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Verify the installation by running automated tests:**
   ```bash
   python scratch/test_pipeline.py
   ```

4. **Launch the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```

---

## 🌐 How to Deploy (Streamlit Cloud)

Streamlit Community Cloud allows you to host Python dashboards for free directly from GitHub.

1. **Push your code to GitHub**:
   Ensure all changes are committed and pushed to your GitHub repository.
   ```bash
   git add .
   git commit -m "Add Streamlit web app, MPT optimizer, and ML models"
   git push origin main
   ```

2. **Deploy on Streamlit**:
   * Visit [share.streamlit.io](https://share.streamlit.io/) and log in using your GitHub account.
   * Click **New App**.
   * Select your Repository (`mutual-fund-analysis-Dashboard-Python-PowerBI`), Branch (`main`), and Main file path (`app.py`).
   * Click **Deploy!** Your app will be live on the web in under 2 minutes.

---

## 🤝 Feedback & Contributions
If you find this project helpful for your recruiter showcase or portfolio, feel free to fork, explore, and leave suggestions! Let's connect on [LinkedIn](https://www.linkedin.com/in/trivedi-nirav-a1760424b).
