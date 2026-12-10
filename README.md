# Walmart Retail Sales & Demand Forecasting using Machine Learning

Business objective:Based on Historical Walmart data predict the future weekly sales, so that stores inventory and business planning can improve.tr

Dataset: 6435 rows, 8 columns
Target: Weekly_Sales

## Models Used
1. Baseline (Lag_1)
2. Linear Regression
3. Random Forest Regressor
4. XGBoost Regressor - Best Model

## Feature Engineering
- Date features: Year, Month, Week, Quarter, Is_December, Is_November
- Lag features: Lag_1, Lag_2, Lag_4
- Rolling Mean: Rolling_Mean_4
- Sales_Diff_1

## Train-Test Split
- Train: 2010-2011
- Test: 2012 (Time-based split, not random)

## How to Run
pip install -r requirements.txt

streamlit run app.py

## Live Link
https://walmart-sales-forecasting-aqdptl9aeejdnxksblbguz.streamlit.app/

## Screenshots
<img width="1916" height="907" alt="results" src="https://github.com/user-attachments/assets/c600cd56-9931-418c-a3c8-79a6b0211013" />

