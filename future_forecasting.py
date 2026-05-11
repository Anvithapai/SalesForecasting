import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

# =====================================================
# CREATE REQUIRED FOLDERS
# =====================================================
os.makedirs("images", exist_ok=True)

# =====================================================
# LOAD BEST MODEL
# =====================================================
print("\nLoading best model...")

model = joblib.load(
    "models/best_model.pkl"
)

print("Model loaded successfully!")

# =====================================================
# LOAD DATASET
# =====================================================
print("\nLoading dataset...")

df = pd.read_csv(
    "data/large_sales_dataset.csv"
)

# =====================================================
# DATE PROCESSING
# =====================================================
df['Date'] = pd.to_datetime(df['Date'])

# =====================================================
# DAILY SALES AGGREGATION
# =====================================================
daily_sales = (
    df.groupby('Date')['Units_Sold']
    .sum()
    .reset_index()
)

# =====================================================
# FEATURE ENGINEERING
# =====================================================
print("\nPerforming feature engineering...")

# Lag Features
daily_sales['Lag_1'] = (
    daily_sales['Units_Sold']
    .shift(1)
)

daily_sales['Lag_7'] = (
    daily_sales['Units_Sold']
    .shift(7)
)

# Rolling Features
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

# Date Features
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

# Remove Null Values
daily_sales = daily_sales.dropna()

print("Feature engineering completed!")

# =====================================================
# LAST VALUES
# =====================================================
last_row = daily_sales.iloc[-1]

lag1 = last_row['Lag_1']
lag7 = last_row['Lag_7']

rolling_mean = last_row['Rolling_Mean_7']
rolling_std = last_row['Rolling_STD_7']

last_date = daily_sales['Date'].max()

# =====================================================
# FUTURE FORECASTING
# =====================================================
print("\nGenerating future sales forecast...")

future_predictions = []
future_dates = []

for i in range(30):

    # Next future date
    future_date = last_date + pd.Timedelta(days=i + 1)

    # Create input dataframe
    future_data = pd.DataFrame([{
        'Lag_1': lag1,
        'Lag_7': lag7,
        'Rolling_Mean_7': rolling_mean,
        'Rolling_STD_7': rolling_std,
        'Month': future_date.month,
        'Day': future_date.day,
        'Weekday': future_date.weekday()
    }])

    # Predict
    prediction = model.predict(future_data)[0]

    # Store prediction
    future_predictions.append(prediction)
    future_dates.append(future_date)

    # Update values for next iteration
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
# SAVE FORECAST CSV
# =====================================================
forecast_df.to_csv(
    "future_sales_forecast.csv",
    index=False
)

print("\nForecast CSV saved successfully!")

print("\nFuture Forecast:")
print(forecast_df.head())

# =====================================================
# VISUALIZATION
# =====================================================
print("\nGenerating forecast graph...")

plt.close('all')

plt.figure(figsize=(15, 7))

# Historical Sales
plt.plot(
    daily_sales['Date'].tail(100),
    daily_sales['Units_Sold'].tail(100),
    label='Historical Sales',
    linewidth=2
)

# Forecasted Sales
plt.plot(
    forecast_df['Date'],
    forecast_df['Forecasted_Sales'],
    label='Forecasted Sales',
    linewidth=2
)

# Titles and Labels
plt.title(
    "30-Day Sales Forecast",
    fontsize=18
)

plt.xlabel(
    "Date",
    fontsize=12
)

plt.ylabel(
    "Units Sold",
    fontsize=12
)

plt.legend()

plt.grid(True)

# Save Graph
plt.savefig(
    "images/future_forecast.png",
    dpi=300,
    bbox_inches='tight'
)

plt.close()

print("\nForecast graph saved successfully!")

print("\nFUTURE FORECASTING COMPLETED SUCCESSFULLY!")