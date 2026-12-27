"""Poredjenje cetiri regresiona modela na istom trening i test skupu."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

sys.path.append(str(Path(__file__).resolve().parent))

from data_cleaning import clean_cars, load_raw
from data_preprocessing import build_preprocessor, split_xy
from feature_engineering import add_features


def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": mse ** 0.5,
        "R2": r2_score(y_true, y_pred),
    }


def compare():
    df = add_features(clean_cars(load_raw()))
    X_train, X_test, y_train, y_test = split_xy(df)

    modeli = {
        "LinearRegression": LinearRegression(),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=42, max_depth=18),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=120, random_state=42, n_jobs=-1, max_depth=22
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
    }

    redovi = []
    for ime, estimator in modeli.items():
        pipe = Pipeline(
            [
                ("prep", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        red = {"model": ime}
        red.update(metrics(y_test, pred))
        redovi.append(red)
        print(ime, {k: round(v, 2) if k != "R2" else round(v, 4) for k, v in red.items() if k != "model"})

    tabela = pd.DataFrame(redovi).sort_values("MAE")
    print()
    print(tabela.to_string(index=False))
    return tabela


if __name__ == "__main__":
    compare()
