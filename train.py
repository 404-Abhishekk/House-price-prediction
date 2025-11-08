import pandas as pd
from math import sqrt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_squared_error 
from tensorflow import keras
data = pd.read_csv("House Price Prediction Dataset.csv")
if "Id" in data.columns:
    data = data.drop("Id", axis=1)
X = data.drop("Price", axis=1)
y = data["Price"]
categorical_cols = ["Location", "Condition", "Garage"]
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

X = X.astype("float32")
y = y.astype("float32")

print("Features after encoding:", list(X.columns)[:10], "...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = keras.Sequential([
keras.layers.Input(shape=(X_train.shape[1],)),
keras.layers.Dense(256, activation='relu'),
keras.layers.Dense(128, activation='relu'),
keras.layers.Dense(64, activation='relu'),
keras.layers.Dense(1) ])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

model.fit(X_train, y_train, epochs=250, batch_size=32,
          validation_split=0.2, verbose=1)

loss, mae = model.evaluate(X_test, y_test, verbose=0)
test_result=model.predict(X_test)
print("Model Performance")
mse = mean_squared_error(y_test,test_result)
rmse = sqrt(mse)
r2 = r2_score(y_test,test_result)
print(f"Test MAE : {mae:.2f}")
print(f"MSE       : {mse:.2f}")
print(f"RMSE      : {rmse:.2f}")
print(f"R² Score  : {r2:.4f}")

model.compile(optimizer="adam", loss="mean_squared_error", metrics=["mean_squared_error"])
model.save("house_price_predictor.h5")