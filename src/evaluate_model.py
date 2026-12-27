import pandas as pd
import joblib
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Stabilim folderul principal
BASE_DIR = Path(__file__).resolve().parent.parent

# Încărcăm datele
df = pd.read_csv(BASE_DIR / "data" / "cars_cleaned.csv")

# Eliminăm rândurile fără preț
df_model = df.dropna(subset=["price_usd"]).copy()

# Separăm caracteristicile și prețul
X = df_model.drop("price_usd", axis=1)
y = df_model["price_usd"]

# Refacem aceeași împărțire a datelor
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Încărcăm modelul antrenat
model = joblib.load(
    BASE_DIR / "models" / "random_forest_car_price.pkl"
)

# Facem predicțiile
y_pred = model.predict(X_test)

# Calculăm metricile
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Afișăm rezultatele
print("Evaluarea modelului Random Forest")
print("--------------------------------")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2:", r2)

# Salvăm rezultatele
results = pd.DataFrame([{
    "Model": "Random Forest",
    "MAE": mae,
    "MSE": mse,
    "RMSE": rmse,
    "R2": r2
}])

results.to_csv(
    BASE_DIR / "data" / "final_model_evaluation.csv",
    index=False
)

print("\nRezultatele au fost salvate cu succes!")