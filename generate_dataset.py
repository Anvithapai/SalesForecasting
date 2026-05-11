import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

# ---------------------------------
# DATE RANGE
# ---------------------------------
start_date = datetime(2020, 1, 1)
end_date = datetime(2025, 12, 31)

dates = pd.date_range(start_date, end_date, freq='D')

# ---------------------------------
# PRODUCTS & STORES
# ---------------------------------
products = [
    "Laptop", "Phone", "Tablet", "Headphones",
    "Smartwatch", "Camera", "Printer",
    "Monitor", "Keyboard", "Mouse"
]

stores = ["S1", "S2", "S3", "S4", "S5"]

data = []

# ---------------------------------
# GENERATE DATA
# ---------------------------------
for date in dates:

    day_of_year = date.timetuple().tm_yday

    for product in products:
        for store in stores:

            # Base demand
            base_sales = np.random.randint(20, 200)

            # Trend growth
            trend = (date.year - 2020) * 5

            # Seasonal effect
            seasonal = 20 * np.sin(2 * np.pi * day_of_year / 365)

            # Weekend effect
            weekend = 15 if date.weekday() >= 5 else 0

            # Promotion effect
            promotion = np.random.choice([0, 1], p=[0.7, 0.3])

            # Holiday effect
            holiday = 1 if date.day % 30 == 0 else 0

            # Final sales
            units_sold = (
                base_sales +
                trend +
                seasonal +
                weekend +
                (promotion * 25) +
                (holiday * 40)
            )

            # Random noise
            units_sold += np.random.normal(0, 10)

            units_sold = max(0, int(units_sold))

            # Revenue
            revenue = units_sold * np.random.randint(300, 3000)

            data.append([
                date,
                product,
                store,
                units_sold,
                revenue,
                promotion,
                holiday
            ])

# ---------------------------------
# DATAFRAME
# ---------------------------------
df = pd.DataFrame(data, columns=[
    "Date",
    "Product_ID",
    "Store_ID",
    "Units_Sold",
    "Revenue",
    "Promotion",
    "Holiday"
])

# ---------------------------------
# SAVE CSV
# ---------------------------------
df.to_csv("data/large_sales_dataset.csv", index=False)

print("Dataset Generated Successfully!")
print(df.head())
print("Shape:", df.shape)