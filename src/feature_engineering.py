"""Nove karakteristike izvedene iz godine, kilometraze, motora, marke i modela."""

REFERENCE_YEAR = 2020  # najnoviji oglas u skupu je iz 2019.


def add_features(df):
    df = df.copy()
    df["car_age"] = REFERENCE_YEAR - df["year"]
    # Da dijeljenje ne padne na autu starom 0 godina.
    godine = df["car_age"].clip(lower=1)
    df["mileage_per_year"] = df["mileage_km"] / godine
    df["engine_volume_liters"] = df["volume_cm3"] / 1000
    df["is_newer_car"] = (df["year"] >= 2015).astype(int)
    df["is_high_mileage"] = (df["mileage_km"] >= 250000).astype(int)
    df["brand_model"] = df["make"] + " " + df["model"]
    return df


if __name__ == "__main__":
    from data_cleaning import clean_cars, load_raw

    df = add_features(clean_cars(load_raw()))
    print(df[["make", "model", "car_age", "mileage_per_year", "engine_volume_liters", "brand_model"]].head())
