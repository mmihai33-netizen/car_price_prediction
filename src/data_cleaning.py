import pandas as pd
import numpy as np
from pathlib import Path

# Stabilim folderul principal al proiectului
BASE_DIR = Path(__file__).resolve().parent.parent

# Încărcăm datele originale
df = pd.read_csv(BASE_DIR / "data" / "cars.csv")

print("Date inițiale:", df.shape)

# Eliminăm duplicatele
df = df.drop_duplicates()

# Corectăm valorile anormale ale capacității motorului
df.loc[
    df["volume(cm3)"] > 10000,
    "volume(cm3)"
] = np.nan

# Eliminăm valorile anormale ale kilometrajului
df.loc[
    df["mileage(kilometers)"] >= 1000000,
    "mileage(kilometers)"
] = np.nan

# Corectăm anul mașinii ZAZ 968
df.loc[
    (df["make"] == "zaz") &
    (df["model"] == "968") &
    (df["year"] == 1910),
    "year"
] = np.nan

# Corectăm prețul suspect al aceleiași mașini
df.loc[
    (df["make"] == "zaz") &
    (df["model"] == "968") &
    (df["priceUSD"] == 48),
    "priceUSD"
] = np.nan

# Salvăm setul de date curățat
df.to_csv(
    BASE_DIR / "data" / "cars_cleaned.csv",
    index=False
)

print("Date după curățare:", df.shape)
print("\nValori lipsă:")
print(df.isnull().sum())

print("\nDatele au fost curățate și salvate cu succes!")