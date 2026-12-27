"""Ciscenje cars.csv: nazivi kolona, nevalidni redovi i prazne kategorije."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "cars.csv"


def load_raw(path=RAW_PATH):
    return pd.read_csv(path)


def clean_cars(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(
        columns={
            "mileage(kilometers)": "mileage_km",
            "volume(cm3)": "volume_cm3",
        }
    )

    for col in ["make", "model", "condition", "fuel_type", "color", "transmission", "drive_unit", "segment"]:
        df[col] = df[col].astype("string").str.strip().str.lower()

    # Prazan pogon i segment nisu razlog da se oglas baci. Model dobija oznaku unknown.
    df["drive_unit"] = df["drive_unit"].fillna("unknown")
    df["segment"] = df["segment"].fillna("unknown")

    prije = len(df)
    # Cijene ispod 200 i iznad 100000 dolara, kilometraza preko milion
    # i godine prije 1980 u ovom skupu izgledaju kao greske unosa.
    df = df[df["year"].between(1980, 2019)]
    df = df[df["priceUSD"].between(200, 100000)]
    df = df[df["mileage_km"].between(0, 1_000_000)]
    df = df[df["volume_cm3"].isna() | df["volume_cm3"].between(500, 8000)]
    df = df.drop_duplicates()
    print(f"Ciscenje: {prije} -> {len(df)} redova")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    ocisceno = clean_cars(load_raw())
    print(ocisceno.head(3).to_string(index=False))
    print("Prazna zapremina ostaje za imputer:", int(ocisceno["volume_cm3"].isna().sum()))
