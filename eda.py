import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------
# CREATE IMAGES FOLDER
# ---------------------------------------
os.makedirs("images", exist_ok=True)

# ---------------------------------------
# LOAD DATA
# ---------------------------------------
df = pd.read_csv("data/large_sales_dataset.csv")

# ---------------------------------------
# BASIC INFO
# ---------------------------------------
print("\n========== DATASET INFO ==========")
print(df.info())

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# ---------------------------------------
# CONVERT DATE
# ---------------------------------------
df['Date'] = pd.to_datetime(df['Date'])

# ---------------------------------------
# DAILY SALES TREND
# ---------------------------------------
daily_sales = df.groupby('Date')['Units_Sold'].sum()

plt.figure(figsize=(14,6))
plt.plot(daily_sales)

plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.grid(True)

plt.savefig("images/daily_sales_trend.png")
plt.show()

# ---------------------------------------
# MONTHLY SALES TREND
# ---------------------------------------
df['Month'] = df['Date'].dt.month

monthly_sales = df.groupby('Month')['Units_Sold'].mean()

plt.figure(figsize=(10,5))

sns.barplot(
    x=monthly_sales.index,
    y=monthly_sales.values
)

plt.title("Average Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Average Units Sold")

plt.savefig("images/monthly_sales_trend.png")
plt.show()

# ---------------------------------------
# PRODUCT-WISE SALES
# ---------------------------------------
product_sales = df.groupby('Product_ID')['Units_Sold'].sum()

plt.figure(figsize=(12,6))

sns.barplot(
    x=product_sales.index,
    y=product_sales.values
)

plt.title("Product-wise Sales")
plt.xlabel("Product")
plt.ylabel("Total Units Sold")
plt.xticks(rotation=45)

plt.savefig("images/product_wise_sales.png")
plt.show()

# ---------------------------------------
# STORE-WISE SALES
# ---------------------------------------
store_sales = df.groupby('Store_ID')['Units_Sold'].sum()

plt.figure(figsize=(8,5))

sns.barplot(
    x=store_sales.index,
    y=store_sales.values
)

plt.title("Store-wise Sales")
plt.xlabel("Store")
plt.ylabel("Total Units Sold")

plt.savefig("images/store_wise_sales.png")
plt.show()

# ---------------------------------------
# PROMOTION IMPACT
# ---------------------------------------
plt.figure(figsize=(8,5))

sns.boxplot(
    x='Promotion',
    y='Units_Sold',
    data=df
)

plt.title("Promotion Impact on Sales")

plt.savefig("images/promotion_impact.png")
plt.show()

# ---------------------------------------
# HOLIDAY IMPACT
# ---------------------------------------
plt.figure(figsize=(8,5))

sns.boxplot(
    x='Holiday',
    y='Units_Sold',
    data=df
)

plt.title("Holiday Impact on Sales")

plt.savefig("images/holiday_impact.png")
plt.show()

# ---------------------------------------
# SALES DISTRIBUTION
# ---------------------------------------
plt.figure(figsize=(10,5))

sns.histplot(
    df['Units_Sold'],
    bins=50,
    kde=True
)

plt.title("Distribution of Units Sold")
plt.xlabel("Units Sold")
plt.ylabel("Frequency")

plt.savefig("images/sales_distribution.png")
plt.show()

# ---------------------------------------
# CORRELATION HEATMAP
# ---------------------------------------
numeric_df = df.select_dtypes(include=['int64', 'float64'])

plt.figure(figsize=(10,6))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.savefig("images/correlation_heatmap.png")
plt.show()

# ---------------------------------------
# WEEKDAY ANALYSIS
# ---------------------------------------
df['Weekday'] = df['Date'].dt.day_name()

weekday_sales = df.groupby('Weekday')['Units_Sold'].mean()

weekday_order = [
    'Monday',
    'Tuesday',
    'Wednesday',
    'Thursday',
    'Friday',
    'Saturday',
    'Sunday'
]

weekday_sales = weekday_sales.reindex(weekday_order)

plt.figure(figsize=(12,5))

sns.barplot(
    x=weekday_sales.index,
    y=weekday_sales.values
)

plt.title("Average Sales by Weekday")
plt.xlabel("Weekday")
plt.ylabel("Average Units Sold")
plt.xticks(rotation=45)

plt.savefig("images/weekday_analysis.png")
plt.show()

print("\n✅ ALL EDA GRAPHS SAVED IN 'images/' FOLDER")