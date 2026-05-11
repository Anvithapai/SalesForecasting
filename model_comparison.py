import warnings
warnings.filterwarnings("ignore")

# =====================================================
# IMPORT LIBRARIES
# =====================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import train_test_split

from statsmodels.tsa.arima.model import ARIMA

# Optional Deep Learning Model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

# =====================================================
# CREATE FOLDERS
# =====================================================
os.makedirs("models", exist_ok=True)
os.makedirs("images", exist_ok=True)

# =====================================================
# LOAD DATA
# =====================================================
print("\nLoading dataset...")

df = pd.read_csv("data/large_sales_dataset.csv")

# =====================================================
# DATE PROCESSING
# =====================================================
df['Date'] = pd.to_datetime(df['Date'])

# =====================================================
# AGGREGATE DAILY SALES
# =====================================================
daily_sales = (
    df.groupby('Date')['Units_Sold']
    .sum()
    .reset_index()
)

print("Dataset Shape:", daily_sales.shape)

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

# Drop Null Values
daily_sales = daily_sales.dropna()

print("Feature Engineering Completed!")

# =====================================================
# FEATURES & TARGET
# =====================================================
X = daily_sales[[
    'Lag_1',
    'Lag_7',
    'Rolling_Mean_7',
    'Rolling_STD_7',
    'Month',
    'Day',
    'Weekday'
]]

y = daily_sales['Units_Sold']

# =====================================================
# TRAIN TEST SPLIT
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)

print("\nTrain Size:", len(X_train))
print("Test Size :", len(X_test))

# =====================================================
# RESULTS STORAGE
# =====================================================
results = []

# =====================================================
# MODEL EVALUATION FUNCTION
# =====================================================
def evaluate_model(name, y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_true, y_pred)

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 4)
    })

    print("\n===================================")
    print(f"MODEL : {name}")
    print("===================================")

    print(f"MAE      : {mae:.2f}")
    print(f"MSE      : {mse:.2f}")
    print(f"RMSE     : {rmse:.2f}")
    print(f"R2 Score : {r2:.4f}")

# =====================================================
# 1. LINEAR REGRESSION
# =====================================================
print("\nTraining Linear Regression...")

lr_model = LinearRegression()

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

evaluate_model(
    "Linear Regression",
    y_test,
    lr_pred
)

# =====================================================
# 2. MOVING AVERAGE
# =====================================================
print("\nTraining Moving Average Model...")

moving_avg_pred = (
    y_test.shift(1)
    .rolling(3)
    .mean()
)

moving_avg_pred = moving_avg_pred.bfill()

evaluate_model(
    "Moving Average",
    y_test,
    moving_avg_pred
)

# =====================================================
# 3. RANDOM FOREST
# =====================================================
print("\nTraining Random Forest...")

rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    max_depth=15
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

evaluate_model(
    "Random Forest",
    y_test,
    rf_pred
)

# =====================================================
# 4. ARIMA
# =====================================================
print("\nTraining ARIMA...")

arima_model = ARIMA(
    y_train,
    order=(5, 1, 0)
)

arima_fit = arima_model.fit()

arima_pred = arima_fit.forecast(
    steps=len(y_test)
)

evaluate_model(
    "ARIMA",
    y_test,
    arima_pred
)

# =====================================================
# 5. LSTM MODEL
# =====================================================
print("\nTraining LSTM...")

# Convert to numpy
X_train_lstm = np.array(X_train)
X_test_lstm = np.array(X_test)

# Reshape for LSTM
X_train_lstm = X_train_lstm.reshape(
    (X_train_lstm.shape[0],
     X_train_lstm.shape[1],
     1)
)

X_test_lstm = X_test_lstm.reshape(
    (X_test_lstm.shape[0],
     X_test_lstm.shape[1],
     1)
)

# Build LSTM Model
lstm_model = Sequential()

lstm_model.add(
    LSTM(
        50,
        activation='relu',
        input_shape=(
            X_train_lstm.shape[1],
            1
        )
    )
)

lstm_model.add(Dense(1))

# Compile
lstm_model.compile(
    optimizer='adam',
    loss='mse'
)

# Train
lstm_model.fit(
    X_train_lstm,
    y_train,
    epochs=3,
    batch_size=32,
    verbose=0
)

# Predict
lstm_pred = lstm_model.predict(
    X_test_lstm
)

lstm_pred = lstm_pred.flatten()

evaluate_model(
    "LSTM",
    y_test,
    lstm_pred
)

# =====================================================
# RESULTS DATAFRAME
# =====================================================
results_df = pd.DataFrame(results)

print("\n===================================")
print("FINAL MODEL COMPARISON")
print("===================================")

print(results_df)

# =====================================================
# SAVE RESULTS CSV
# =====================================================
results_df.to_csv(
    "model_results.csv",
    index=False
)

print("\nModel results saved!")

# =====================================================
# BEST MODEL SELECTION
# =====================================================
best_model = results_df.loc[
    results_df['RMSE'].idxmin()
]

print("\n===================================")
print("BEST MODEL")
print("===================================")

print(best_model)

# =====================================================
# SAVE BEST MODEL
# =====================================================
joblib.dump(
    rf_model,
    "models/best_model.pkl"
)

print("\nBest model saved successfully!")

# =====================================================
# FORECAST VISUALIZATION
# =====================================================
print("\nGenerating forecast comparison graph...")

plt.close('all')

plt.figure(figsize=(16, 7))

# Actual
plt.plot(
    y_test.values,
    label='Actual Sales',
    linewidth=2
)

# Random Forest
plt.plot(
    rf_pred,
    label='Random Forest Prediction'
)

# ARIMA
plt.plot(
    arima_pred,
    label='ARIMA Prediction'
)

# LSTM
plt.plot(
    lstm_pred,
    label='LSTM Prediction'
)

plt.title(
    "Sales Forecast Comparison",
    fontsize=18
)

plt.xlabel(
    "Time",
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
    "images/model_forecast_comparison.png",
    dpi=300,
    bbox_inches='tight'
)

plt.close()

print("\nForecast comparison graph saved!")

print("\nPROJECT MODEL TRAINING COMPLETED SUCCESSFULLY!")