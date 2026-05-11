import joblib
import pandas as pd

model = joblib.load("models/sales_model.pkl")

def predict(input_data):
    df = pd.DataFrame([input_data])
    prediction = model.predict(df)
    return prediction[0]