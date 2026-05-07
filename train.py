import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from xgboost import XGBRegressor
import joblib
import warnings

warnings.filterwarnings('ignore')

# ============================================
# LOAD DATA
# ============================================

df = pd.read_excel('data/Forecasting Case- Study.xlsx')

# Rename Total column to Sales

df = df.rename(columns={'Total': 'Sales'})

# Convert Date column

df['Date'] = pd.to_datetime(df['Date'])

# ============================================
# WEEKLY AGGREGATION
# ============================================

weekly_df = df.groupby(
    ['State', pd.Grouper(key='Date', freq='W')]
)['Sales'].sum().reset_index()

df = weekly_df

# ============================================
# FEATURE ENGINEERING
# ============================================

df = df.sort_values('Date')

# Lag Features

df['lag_1'] = df['Sales'].shift(1)
df['lag_7'] = df['Sales'].shift(7)
df['lag_30'] = df['Sales'].shift(30)

# Rolling Features

df['rolling_mean_7'] = df['Sales'].rolling(window=7).mean()
df['rolling_std_7'] = df['Sales'].rolling(window=7).std()

# Date Features

df['day'] = df['Date'].dt.day
df['month'] = df['Date'].dt.month
df['weekday'] = df['Date'].dt.weekday

# Weekend Flag

df['is_weekend'] = np.where(df['weekday'] >= 5, 1, 0)

# Remove nulls

df = df.dropna()

# ============================================
# TRAIN TEST SPLIT
# ============================================

train_size = int(len(df) * 0.8)

train = df.iloc[:train_size]
test = df.iloc[train_size:]

features = [
    'lag_1',
    'lag_7',
    'lag_30',
    'rolling_mean_7',
    'rolling_std_7',
    'day',
    'month',
    'weekday',
    'is_weekend'
]

X_train = train[features]
y_train = train['Sales']

X_test = test[features]
y_test = test['Sales']

results = {}

# ============================================
# MODEL 1 : SARIMA
# ============================================

print("Training SARIMA...")

sarima_model = SARIMAX(
    train['Sales'],
    order=(1,1,1),
    seasonal_order=(1,1,1,12)
)

sarima_fit = sarima_model.fit(disp=False)

sarima_pred = sarima_fit.forecast(steps=len(test))

sarima_rmse = np.sqrt(mean_squared_error(y_test, sarima_pred))

results['SARIMA'] = sarima_rmse

print("SARIMA RMSE:", sarima_rmse)

# ============================================
# MODEL 2 : PROPHET
# ============================================

print("Training Prophet...")

prophet_df = train[['Date', 'Sales']]
prophet_df.columns = ['ds', 'y']

prophet_model = Prophet()

prophet_model.fit(prophet_df)

future = prophet_model.make_future_dataframe(periods=len(test))

forecast = prophet_model.predict(future)

prophet_pred = forecast['yhat'].tail(len(test)).values

prophet_rmse = np.sqrt(mean_squared_error(y_test, prophet_pred))

results['Prophet'] = prophet_rmse

print("Prophet RMSE:", prophet_rmse)

# ============================================
# MODEL 3 : XGBOOST
# ============================================

print("Training XGBoost...")

xgb_model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5
)

xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)

xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))

results['XGBoost'] = xgb_rmse

print("XGBoost RMSE:", xgb_rmse)

# ============================================
# BEST MODEL
# ============================================

best_model_name = min(results, key=results.get)

print("\nBest Model:", best_model_name)

print(results)

# ============================================
# SAVE MODEL
# ============================================

if best_model_name == 'XGBoost':
    joblib.dump(xgb_model, 'models/best_model.pkl')

elif best_model_name == 'SARIMA':
    sarima_fit.save('models/best_model.pkl')

print("Best model saved successfully")

# ============================================
# FUTURE FORECASTING
# ============================================

future_predictions = []

last_data = df.tail(8).copy()

for i in range(8):

    row = last_data.iloc[-1:]

    pred = xgb_model.predict(row[features])[0]

    future_predictions.append(pred)

print("\nNext 8 Week Forecast:")

print(future_predictions)

forecast_df = pd.DataFrame({
    'Week': range(1,9),
    'Forecast': future_predictions
})

forecast_df.to_csv(
    'outputs/forecast.csv',
    index=False
)

print("Forecast saved successfully")