from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load('models/best_model.pkl')

@app.get('/')
def home():
    return {'message': 'Forecast API Running'}

@app.post('/predict')
def predict(
    lag_1: float,
    lag_7: float,
    lag_30: float,
    rolling_mean_7: float,
    rolling_std_7: float,
    day: int,
    month: int,
    weekday: int,
    is_weekend: int
):

    data = pd.DataFrame({
        'lag_1': [lag_1],
        'lag_7': [lag_7],
        'lag_30': [lag_30],
        'rolling_mean_7': [rolling_mean_7],
        'rolling_std_7': [rolling_std_7],
        'day': [day],
        'month': [month],
        'weekday': [weekday],
        'is_weekend': [is_weekend]
    })

    prediction = model.predict(data)[0]

    return {
        'forecasted_sales': float(prediction)
    }