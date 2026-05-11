# =====================================================
# SALES FORECASTING SYSTEM - STREAMLIT DASHBOARD
# =====================================================

# =====================================================
# IMPORT LIBRARIES
# =====================================================
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from datetime import timedelta

# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="Sales Forecasting System",
    page_icon="📈",
    layout="wide"
)

# =====================================================
# TITLE
# =====================================================
st.title("📈 Sales Forecasting System")

st.markdown("""
### AI-Powered Sales Forecasting Dashboard
Predict future sales using Machine Learning and Time Series Analysis.
""")

# =====================================================
# LOAD DATA
# =====================================================
@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/large_sales_dataset.csv"
    )

    df['Date'] = pd.to_datetime(
        df['Date']
    )

    return df

df = load_data()

# =====================================================
# LOAD MODEL
# =====================================================
@st.cache_resource
def load_model():

    model = joblib.load(
        "models/best_model.pkl"
    )

    return model

model = load_model()

# =====================================================
# DAILY SALES
# =====================================================
daily_sales = (
    df.groupby('Date')['Units_Sold']
    .sum()
    .reset_index()
)

# =====================================================
# FEATURE ENGINEERING
# =====================================================
daily_sales['Lag_1'] = (
    daily_sales['Units_Sold']
    .shift(1)
)

daily_sales['Lag_7'] = (
    daily_sales['Units_Sold']
    .shift(7)
)

daily_sales['Rolling_Mean_7'] = (
    daily_sales['Units_Sold']
    .rolling(window=7)
    .mean()
)

daily_sales['Rolling_STD_7'] = (
    daily_sales['Units_Sold']
    .rolling(window=7)
    .std()
)

daily_sales['Month'] = (
    daily_sales['Date']
    .dt.month
)

daily_sales['Day'] = (
    daily_sales['Date']
    .dt.day
)

daily_sales['Weekday'] = (
    daily_sales['Date']
    .dt.weekday
)

daily_sales = daily_sales.dropna()

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("📅 Forecast Settings")

latest_date = daily_sales['Date'].max()

default_start = latest_date + timedelta(days=1)

default_end = default_start + timedelta(days=30)

start_date = st.sidebar.date_input(
    "Select Forecast Start Date",
    value=default_start
)

end_date = st.sidebar.date_input(
    "Select Forecast End Date",
    value=default_end
)

# =====================================================
# VALIDATION
# =====================================================
if start_date <= latest_date.date():

    st.error(
        "Start date must be after the last available dataset date."
    )

    st.stop()

if end_date <= start_date:

    st.error(
        "End date must be after start date."
    )

    st.stop()

# =====================================================
# NUMBER OF FORECAST DAYS
# =====================================================
forecast_days = (
    end_date - start_date
).days + 1

# =====================================================
# HISTORICAL SALES GRAPH
# =====================================================
st.subheader("📊 Historical Sales Trend")

sales_fig = px.line(
    daily_sales,
    x='Date',
    y='Units_Sold',
    title='Historical Daily Sales'
)

st.plotly_chart(
    sales_fig,
    use_container_width=True
)

# =====================================================
# INITIAL VALUES
# =====================================================
last_row = daily_sales.iloc[-1]

lag1 = last_row['Lag_1']
lag7 = last_row['Lag_7']

rolling_mean = last_row['Rolling_Mean_7']
rolling_std = last_row['Rolling_STD_7']

# =====================================================
# FUTURE FORECASTING
# =====================================================
future_predictions = []
future_dates = []

for i in range(forecast_days):

    future_date = pd.to_datetime(
        start_date
    ) + pd.Timedelta(days=i)

    future_data = pd.DataFrame([{
        'Lag_1': lag1,
        'Lag_7': lag7,
        'Rolling_Mean_7': rolling_mean,
        'Rolling_STD_7': rolling_std,
        'Month': future_date.month,
        'Day': future_date.day,
        'Weekday': future_date.weekday()
    }])

    prediction = model.predict(
        future_data
    )[0]

    future_predictions.append(prediction)

    future_dates.append(future_date)

    # Update Features
    lag7 = lag1
    lag1 = prediction

    rolling_mean = (
        rolling_mean + prediction
    ) / 2

# =====================================================
# FORECAST DATAFRAME
# =====================================================
forecast_df = pd.DataFrame({
    'Date': future_dates,
    'Forecasted_Sales': future_predictions
})

# =====================================================
# FORECAST GRAPH
# =====================================================
st.subheader("🔮 Future Sales Forecast")

forecast_fig = px.line(
    forecast_df,
    x='Date',
    y='Forecasted_Sales',
    title=f'Sales Forecast from {start_date} to {end_date}'
)

st.plotly_chart(
    forecast_fig,
    use_container_width=True
)

# =====================================================
# FORECAST TABLE
# =====================================================
st.subheader("📅 Forecast Data")

st.dataframe(
    forecast_df,
    use_container_width=True
)

# =====================================================
# TOP PRODUCTS
# =====================================================
st.subheader("🏆 Top Selling Products")

top_products = (
    df.groupby('Product_ID')['Units_Sold']
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

top_fig = px.bar(
    x=top_products.index,
    y=top_products.values,
    labels={
        'x': 'Product ID',
        'y': 'Units Sold'
    },
    title='Top 10 Selling Products'
)

st.plotly_chart(
    top_fig,
    use_container_width=True
)

# =====================================================
# DOWNLOAD REPORT
# =====================================================
st.subheader("📥 Download Forecast Report")

csv = forecast_df.to_csv(
    index=False
)

st.download_button(
    label="Download Forecast CSV",
    data=csv,
    file_name='future_sales_forecast.csv',
    mime='text/csv'
)

