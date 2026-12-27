# Predikcija cijene polovnih automobila

Projekat procjenjuje cijenu polovnog automobila u dolarima, kolona `priceUSD`. Ulaz su marka, model, godina, stanje, kilometraza, gorivo, zapremina motora, boja, mjenjac, pogon i segment.

## Podaci

`data/cars.csv` ima 56.244 oglasa. Poslije ciscenja ostaje 55.347. Izbaceni su redovi sa godinom prije 1980, cijenom ispod 200 ili iznad 100.000 dolara, kilometrazom preko 1.000.000 km i nevazecim motorom. Prazan pogon i segment dobijaju oznaku `unknown`. Prazna zapremina motora se popunjava medijanom u pipeline-u.

Nove karakteristike:

- `car_age`: 2020 minus godina proizvodnje, jer je najnoviji oglas iz 2019.
- `mileage_per_year`: kilometraza podijeljena staroscu
- `engine_volume_liters`: zapremina u litrima
- `is_newer_car`: godiste 2015 ili novije
- `is_high_mileage`: 250.000 km ili vise
- `brand_model`: marka i model zajedno

## Pokretanje

```bash
pip install -r requirements.txt
python src/data_cleaning.py
python src/feature_engineering.py
python src/model_comparison.py
python src/model_training.py
python src/model_evaluation.py
```

Sveska sa analizom je `notebooks/01_eda.ipynb`.

## Modeli

Sva cetiri modela koriste isti trening i test skup, 80:20, `random_state=42`.

| Model | MAE | RMSE | R2 |
| --- | ---: | ---: | ---: |
| Random Forest | 1019 | 2013 | 0.929 |
| Decision Tree | 1251 | 2575 | 0.883 |
| Gradient Boosting | 1446 | 2475 | 0.892 |
| Linear Regression | 1887 | 3304 | 0.807 |

MAE je prosjecna greska u dolarima. Random Forest u prosjeku grijesi oko 1019 dolara, najmanje od cetiri modela, i ima najvisi R2. Zato je on sacuvan u `models/car_price_model.joblib`.

Linearna regresija je najslabija jer cijena ne raste ravnomjerno sa godinom i kilometrazom. Jedno stablo je bolje, ali suma vise stabala manje grijesi na novim oglasima.

Za primjer iz zadatka, Volkswagen Golf iz 2014, dizel, 180.000 km, model predvidja oko 13105 dolara. To je procjena, ne tacna cijena svakog oglasa.
