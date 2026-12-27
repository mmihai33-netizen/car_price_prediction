import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

# Stabilim folderul principal al proiectului
BASE_DIR = Path(__file__).resolve().parent.parent

# Încărcăm datele
df = pd.read_csv(BASE_DIR / "data" / "cars_cleaned.csv")

# Eliminăm rândurile fără preț
df_model = df.dropna(subset=["price_usd"]).copy()

# Separăm caracteristicile de variabila țintă
X = df_model.drop("price_usd", axis=1)
y = df_model["price_usd"]

# Identificăm coloanele numerice și categorice
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

# Preprocesarea datelor numerice
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Preprocesarea datelor categorice
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="Unknown"
    )),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combinăm transformările
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Împărțim datele în set de antrenare și testare
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Construim modelul Random Forest
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Antrenăm modelul
model.fit(X_train, y_train)

# Creăm folderul models dacă nu există
models_dir = BASE_DIR / "models"
models_dir.mkdir(exist_ok=True)

# Salvăm modelul
joblib.dump(
    model,
    models_dir / "random_forest_car_price.pkl"
)

print("Modelul Random Forest a fost antrenat cu succes!")
print("Număr de exemple pentru antrenare:", len(X_train))
print("Număr de exemple pentru testare:", len(X_test))
print("Modelul a fost salvat în folderul models.")