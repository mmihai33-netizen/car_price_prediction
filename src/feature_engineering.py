import pandas as pd
from pathlib import Path

# Stabilim folderul principal al proiectului
BASE_DIR = Path(__file__).resolve().parent.parent

# Încărcăm datele curățate
df = pd.read_csv(BASE_DIR / "data" / "cars_cleaned.csv")

# Redenumim coloanele
df = df.rename(columns={
    "priceUSD": "price_usd",
    "mileage(kilometers)": "mileage_km",
    "volume(cm3)": "volume_cm3"
})

# Calculăm vârsta mașinii
df["car_age"] = 2026 - df["year"]

# Transformăm capacitatea motorului în litri
df["engine_volume_liters"] = df["volume_cm3"] / 1000

# Calculăm kilometrajul mediu anual
df["mileage_per_year"] = (
    df["mileage_km"] / df["car_age"]
)

# Salvăm datele cu noile caracteristici
df.to_csv(
    BASE_DIR / "data" / "cars_cleaned.csv",
    index=False
)

print("Caracteristici noi create cu succes!")
print("\nColoane disponibile:")
print(df.columns.tolist())

print("\nDimensiunea setului de date:", df.shape)