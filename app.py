import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

@st.cache_resource
def load_model():
    return joblib.load("xgb_model.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv("data/Walmart.csv")
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
    return df

model = load_model()
features = joblib.load("features.pkl")
df = load_data()

st.set_page_config(page_title="Walmart Sales Forecasting", layout="wide")
st.title("🛒 Walmart Retail Sales & Demand Forecasting")
st.write("Predict Future Weekly Sales From Historical data - XGBoost Model (MAPE: 5.14%)")

# Model load
model = joblib.load("xgb_model.pkl")
features = joblib.load("features.pkl")
df = pd.read_csv("data/Walmart.csv")
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Sidebar
st.sidebar.header("Store Select Karo")
store = st.sidebar.selectbox("Store Number", sorted(df['Store'].unique()))
holiday = st.sidebar.selectbox("Holiday Week?", [0, 1])
temp = st.sidebar.slider("Temperature", -10.0, 100.0, 60.0)
fuel = st.sidebar.slider("Fuel Price", 2.0, 5.0, 3.5)
cpi = st.sidebar.slider("CPI", 120.0, 230.0, 180.0)
unemp = st.sidebar.slider("Unemployment", 3.0, 15.0, 7.5)

# Last data of that store for Lag
store_data = df[df['Store'] == store].sort_values('Date')
last = store_data.iloc[-1]
lag1 = store_data.iloc[-1]['Weekly_Sales']
lag2 = store_data.iloc[-2]['Weekly_Sales']
lag4 = store_data.iloc[-4]['Weekly_Sales']
roll = store_data.tail(4)['Weekly_Sales'].mean()

st.subheader(f"Store {store} - Last Week Info")
st.write(f"Last Date: {last['Date'].date()} | Last Sale: ${lag1:,.0f} | 4-Week Avg: ${roll:,.0f}")

# Predict button
if st.button("🔮 Predict Next Week Sales"):
    # Input banayo - Year, Month, Week current se
    import datetime
    today = pd.Timestamp.now()
    input_data = pd.DataFrame([{
        'Store': store, 'Holiday_Flag': holiday, 'Temperature': temp,
        'Fuel_Price': fuel, 'CPI': cpi, 'Unemployment': unemp,
        'Year': today.year, 'Month': today.month, 'Week': today.isocalendar().week,
        'Quarter': today.quarter, 'Is_December': 1 if today.month==12 else 0,
        'Is_November': 1 if today.month==11 else 0,
        'Lag_1': lag1, 'Lag_2': lag2, 'Lag_4': lag4, 'Rolling_Mean_4': roll
    }])[features]
    
    pred = model.predict(input_data)[0]
    st.success(f"### Predicted Next Week Sales: ${pred:,.0f}")
    

# Dashboard - Store graph
# Dashboard - Store graph - Center me + Saaf X-axis
st.subheader(f"Store {store} - Sales Trend")

import matplotlib.dates as mdates

# Center karne ke liye 3 column banaye, graph beech wale me
col1, col2, col3 = st.columns([1, 3, 1])
with col2:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(store_data['Date'], store_data['Weekly_Sales'])
    ax.set_title(f"Store {store} Weekly Sales (2010-2012)")
    ax.set_ylabel("Sales")
    # X-axis - sirf har 6 mahine me ek date dikhegi, isliye chipkegi nahi
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=30)
    plt.tight_layout()
    st.pyplot(fig) 
    
st.subheader("Model Performance")
st.table(pd.DataFrame({
    'Model': ['Baseline', 'Linear Regression', 'Random Forest', 'XGBoost'],
    'MAPE %': [5.81, 9.85, 5.92, 5.14],
    'R2': [0.970, 0.941, 0.979, 0.984]
}))
