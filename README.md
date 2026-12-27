# Car Price Prediction

## Project Overview

This project uses Machine Learning to predict the prices of used cars based on their technical characteristics and other features.

The goal is to analyze a dataset of used cars, clean and preprocess the data, train several regression models, compare their performance, and select the best-performing model.

## Dataset

The dataset contains 56,244 original records and 12 columns describing used cars.

Features include:
- Make
- Model
- Year
- Condition
- Mileage
- Fuel type
- Engine volume
- Color
- Transmission
- Drive unit
- Segment

Target variable: `price_usd`

After data cleaning, the dataset contains 56,157 records.

## Data Cleaning and Feature Engineering

The following operations were performed:
- Removed duplicate records.
- Identified and handled suspicious engine volume values.
- Handled unrealistic mileage values.
- Corrected suspicious year and price records.
- Handled missing values through preprocessing.
- Created new features:
  - `car_age`
  - `engine_volume_liters`
  - `mileage_per_year`

## Machine Learning Models

Four regression algorithms were trained and evaluated:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

## Model Evaluation

The models were evaluated using:
- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² Score

### Model Comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 1062.38 | 2491.66 | 0.9102 |
| Gradient Boosting | 1548.90 | 2868.94 | 0.8809 |
| Decision Tree | 1357.37 | 2927.19 | 0.8760 |
| Linear Regression | 2111.98 | 4386.41 | 0.7216 |

Random Forest achieved the best overall performance.

The final model explains approximately 91% of the variance in car prices on the test dataset.

## Final Model

The selected model is Random Forest Regressor with:
- 100 estimators
- Random state: 42

The trained model is saved as:

`models/random_forest_car_price.pkl`

## Project Structure

```text
car-price-prediction/
│
├── data/
│   ├── cars.csv
│   ├── cars_cleaned.csv
│   ├── model_comparison.csv
│   ├── final_model_evaluation.csv
│   └── actual_vs_predicted.png
│
├── models/
│   └── random_forest_car_price.pkl
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   └── evaluate_model.py
│
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/mmihai33-netizen/car_price_prediction.git
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the scripts in the following order:

```bash
python src/data_cleaning.py
python src/feature_engineering.py
python src/train_model.py
python src/evaluate_model.py
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook
- VS Code

## Conclusion

The project demonstrates the complete workflow of a Machine Learning regression task, from data exploration and cleaning to model training, evaluation, and saving the final model.

Random Forest was selected as the final model, achieving an R² score of approximately 0.91.