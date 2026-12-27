"""Trenira finalni model i cuva ga u models/car_price_model.joblib."""

import sys
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

sys.path.append(str(Path(__file__).resolve().parent))

from data_cleaning import clean_cars, load_raw
from data_preprocessing import CATEGORICAL, NUMERIC, build_preprocessor, split_xy
from feature_engineering import add_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "car_price_model.joblib"


def build_model():
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=120,
                    random_state=42,
                    n_jobs=-1,
                    max_depth=22,
                ),
            ),
        ]
    )


def train_and_save():
    df = add_features(clean_cars(load_raw()))
    X_train, X_test, y_train, y_test = split_xy(df)
    model = build_model()
    model.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "numeric": NUMERIC,
            "categorical": CATEGORICAL,
        },
        MODEL_PATH,
        compress=3,
    )
    print("Sacuvano:", MODEL_PATH)
    return model, X_test, y_test


if __name__ == "__main__":
    train_and_save()
