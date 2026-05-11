import pandas as pd

# ---------------------------------
# LOAD DATA
# ---------------------------------
def load_data(path):

    df = pd.read_csv(path)

    # Convert date
    df['Date'] = pd.to_datetime(df['Date'])

    return df

# ---------------------------------
# CLEAN DATA
# ---------------------------------
def clean_data(df):

    # Remove duplicates
    df = df.drop_duplicates()

    # Fill missing values
    df = df.fillna(method='ffill')

    # Remove negative sales
    df = df[df['Units_Sold'] >= 0]

    return df

# ---------------------------------
# FEATURE ENGINEERING
# ---------------------------------
def feature_engineering(df):

    # Date features
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['Weekday'] = df['Date'].dt.weekday

    # Aggregate daily sales
    df = df.groupby('Date').agg({
        'Units_Sold': 'sum',
        'Revenue': 'sum',
        'Promotion': 'mean',
        'Holiday': 'max'
    }).reset_index()

    # Lag features
    df['Lag_1'] = df['Units_Sold'].shift(1)
    df['Lag_7'] = df['Units_Sold'].shift(7)

    # Rolling mean
    df['Rolling_Mean_7'] = df['Units_Sold'].rolling(7).mean()

    # Remove null values
    df = df.dropna()

    return df