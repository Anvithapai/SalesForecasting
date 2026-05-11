import pandas as pd

# ---------------------------------------
# FEATURE ENGINEERING FUNCTION
# ---------------------------------------
def create_features(df):

    # Convert date
    df['Date'] = pd.to_datetime(df['Date'])

    # Aggregate daily sales
    daily_sales = df.groupby('Date')[
        'Units_Sold'
    ].sum().reset_index()

    # -----------------------------------
    # DATE FEATURES
    # -----------------------------------
    daily_sales['Year'] = (
        daily_sales['Date'].dt.year
    )

    daily_sales['Month'] = (
        daily_sales['Date'].dt.month
    )

    daily_sales['Day'] = (
        daily_sales['Date'].dt.day
    )

    daily_sales['Weekday'] = (
        daily_sales['Date'].dt.weekday
    )

    # -----------------------------------
    # LAG FEATURES
    # -----------------------------------
    daily_sales['Lag_1'] = (
        daily_sales['Units_Sold']
        .shift(1)
    )

    daily_sales['Lag_7'] = (
        daily_sales['Units_Sold']
        .shift(7)
    )

    # -----------------------------------
    # ROLLING FEATURES
    # -----------------------------------
    daily_sales['Rolling_Mean_7'] = (
        daily_sales['Units_Sold']
        .rolling(7)
        .mean()
    )

    daily_sales['Rolling_STD_7'] = (
        daily_sales['Units_Sold']
        .rolling(7)
        .std()
    )

    # -----------------------------------
    # DROP NULL VALUES
    # -----------------------------------
    daily_sales = daily_sales.dropna()

    return daily_sales