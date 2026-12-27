"""Evaluacija sacuvanog modela: MAE, MSE, RMSE, R2 i primjeri gresaka."""

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(str(Path(__file__).resolve().parent))

from data_cleaning import clean_cars, load_raw
from data_preprocessing import split_xy
from feature_engineering import add_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "car_price_model.joblib"


def evaluate():
    paket = joblib.load(MODEL_PATH)
    model = paket["model"]
    df = add_features(clean_cars(load_raw()))
    _, X_test, _, y_test = split_xy(df)
    pred = model.predict(X_test)

    mse = mean_squared_error(y_test, pred)
    print("MAE:", round(mean_absolute_error(y_test, pred), 2))
    print("MSE:", round(mse, 2))
    print("RMSE:", round(mse ** 0.5, 2))
    print("R2:", round(r2_score(y_test, pred), 4))

    primjeri = pd.DataFrame(
        {
            "stvarna_cijena": y_test.to_numpy()[:8],
            "predvidjena_cijena": pred[:8].round(0),
        }
    )
    primjeri["greska"] = (primjeri["predvidjena_cijena"] - primjeri["stvarna_cijena"]).abs()
    print()
    print(primjeri.to_string(index=False))
    print()
    print("MAE je prosjecna greska u dolarima. To je najlaksi broj za tim.")
    return primjeri


if __name__ == "__main__":
    evaluate()
