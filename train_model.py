import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from sklearn.model_selection import train_test_split

from statsmodels.tsa.arima.model import ARIMA

import joblib

from feature_engineering import create_features

# ---------------------------------------
# LOAD DATA
# ---------------------------------------
df = pd.read_csv(
    "data/large_sales_dataset.csv"
)

# ---------------------------------------
# FEATURE ENGINEERING
# ---------------------------------------
daily_sales = create_features(df)

# ---------------------------------------
# FEATURES & TARGET
# ---------------------------------------
X = daily_sales[[
    'Lag_1',
    'Lag_7',
    'Rolling_Mean_7',
    'Rolling_STD_7'
]]

y = daily_sales['Units_Sold']

# ---------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    shuffle=False,
    test_size=0.2
)

# ---------------------------------------
# RESULTS STORAGE
# ---------------------------------------
results = []

# ---------------------------------------
# EVALUATION FUNCTION
# ---------------------------------------
def evaluate_model(name, y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse
    })

    print("\n================================")
    print(name)
    print("MAE :", mae)
    print("MSE :", mse)
    print("RMSE:", rmse)

# ==================================================
# 1. LINEAR REGRESSION
# ==================================================
lr_model = LinearRegression()

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

evaluate_model(
    "Linear Regression",
    y_test,
    lr_pred
)

# ==================================================
# 2. RANDOM FOREST
# ==================================================
rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

evaluate_model(
    "Random Forest",
    y_test,
    rf_pred
)

# ==================================================
# 3. MOVING AVERAGE
# ==================================================
moving_avg_pred = (
    y_test.shift(1)
    .rolling(3)
    .mean()
)

moving_avg_pred = (
    moving_avg_pred
    .bfill()
)

evaluate_model(
    "Moving Average",
    y_test,
    moving_avg_pred
)

# ==================================================
# 4. ARIMA
# ==================================================
arima_model = ARIMA(
    y_train,
    order=(5,1,0)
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

# ==================================================
# RESULTS TABLE
# ==================================================
results_df = pd.DataFrame(results)

print("\n========== FINAL RESULTS ==========")
print(results_df)

# ---------------------------------------
# SAVE RESULTS
# ---------------------------------------
results_df.to_csv(
    "model_results.csv",
    index=False
)

# ==================================================
# BEST MODEL SELECTION
# ==================================================
best_model = results_df.loc[
    results_df['RMSE'].idxmin()
]

print("\n========== BEST MODEL ==========")
print(best_model)

# ==================================================
# SAVE BEST MODEL
# ==================================================
joblib.dump(
    rf_model,
    "models/best_model.pkl"
)

print("\n✅ Best model saved!")

# ==================================================
# FORECAST VISUALIZATION
# ==================================================
plt.figure(figsize=(14,6))

plt.plot(
    y_test.values,
    label='Actual Sales'
)

plt.plot(
    rf_pred,
    label='Random Forest'
)

plt.plot(
    arima_pred,
    label='ARIMA'
)

plt.legend()

plt.title(
    "Actual vs Predicted Sales"
)

plt.xlabel("Time")

plt.ylabel("Units Sold")

plt.grid(True)

plt.savefig(
    "images/model_comparison.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("\n✅ Forecast graph saved!")