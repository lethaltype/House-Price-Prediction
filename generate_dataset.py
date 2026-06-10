# =============================================================================
# generate_dataset.py — Synthetic Housing Dataset Generator
# =============================================================================
# Run once to create data/raw/housing.csv before training.
# The synthetic data realistically mirrors the Ames Housing dataset schema.
# =============================================================================

import numpy as np
import pandas as pd
import os

from config import RAW_DATA_FILE, RANDOM_STATE

np.random.seed(RANDOM_STATE)
N = 1_500   # number of houses

NEIGHBORHOODS = [
    "CollgCr", "Veenker", "Crawfor", "NoRidge", "Mitchel",
    "Somerst", "NWAmes",  "OldTown", "BrkSide", "Sawyer",
]
HOUSE_STYLES  = ["1Story", "2Story", "1.5Fin", "SFoyer", "SLvl"]
SALE_CONDS    = ["Normal", "Abnorml", "Partial", "AdjLand", "Alloca", "Family"]

# ── Core numerical features ───────────────────────────────────────────────────
overall_qual   = np.random.randint(1, 11, N)
overall_cond   = np.random.randint(1, 10, N)
year_built     = np.random.randint(1900, 2011, N)
year_remod     = np.clip(year_built + np.random.randint(0, 50, N), year_built, 2010)
lot_area       = np.random.normal(10_500, 9_000, N).clip(1_300, 215_000).astype(int)
gr_liv_area    = np.random.normal(1_500, 500, N).clip(334, 5_642).astype(int)
total_bsmt_sf  = np.random.normal(1_000, 400, N).clip(0, 6_110).astype(int)
full_bath      = np.random.choice([0, 1, 2, 3], N, p=[0.02, 0.35, 0.55, 0.08])
bedroom_abv    = np.random.choice([0, 1, 2, 3, 4, 5], N, p=[0.01, 0.10, 0.30, 0.40, 0.15, 0.04])
tot_rms        = bedroom_abv + np.random.randint(2, 5, N)
garage_cars    = np.random.choice([0, 1, 2, 3], N, p=[0.05, 0.25, 0.60, 0.10])
garage_area    = (garage_cars * np.random.normal(220, 30, N)).clip(0, 1_418).astype(int)
neighborhood   = np.random.choice(NEIGHBORHOODS, N)
house_style    = np.random.choice(HOUSE_STYLES, N)
sale_condition = np.random.choice(SALE_CONDS, N, p=[0.82, 0.07, 0.05, 0.02, 0.02, 0.02])

# ── Realistic price formula ───────────────────────────────────────────────────
nbhd_premium = {nb: v for nb, v in zip(NEIGHBORHOODS, [
    10_000, 25_000, 15_000, 50_000, 5_000,
    20_000, 8_000,  -10_000, -20_000, -5_000,
])}

sale_price = (
    50_000
    + overall_qual   * 8_500
    + overall_cond   * 1_200
    + gr_liv_area    * 55
    + total_bsmt_sf  * 25
    + garage_area    * 30
    + full_bath      * 8_000
    + bedroom_abv    * 4_000
    + (2024 - year_built) * -200
    + np.array([nbhd_premium[n] for n in neighborhood])
    + np.random.normal(0, 15_000, N)
).clip(35_000, 800_000).astype(int)

# ── Introduce realistic missingness ──────────────────────────────────────────
def add_missing(arr, frac=0.03):
    mask = np.random.random(len(arr)) < frac
    result = arr.astype(float)
    result[mask] = np.nan
    return result

# ── Assemble DataFrame ────────────────────────────────────────────────────────
df = pd.DataFrame({
    "LotArea":        add_missing(lot_area,      0.01),
    "YearBuilt":      year_built,
    "YearRemodAdd":   year_remod,
    "TotalBsmtSF":    add_missing(total_bsmt_sf, 0.02),
    "GrLivArea":      gr_liv_area,
    "FullBath":       full_bath,
    "BedroomAbvGr":   bedroom_abv,
    "TotRmsAbvGrd":   tot_rms,
    "GarageCars":     add_missing(garage_cars,   0.03),
    "GarageArea":     add_missing(garage_area,   0.03),
    "OverallQual":    overall_qual,
    "OverallCond":    overall_cond,
    "Neighborhood":   neighborhood,
    "HouseStyle":     house_style,
    "SaleCondition":  sale_condition,
    "SalePrice":      sale_price,
})

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(RAW_DATA_FILE), exist_ok=True)
df.to_csv(RAW_DATA_FILE, index=False)
print(f"✅  Dataset generated → {RAW_DATA_FILE}")
print(f"   Shape     : {df.shape}")
print(f"   Price range: ${df['SalePrice'].min():,} – ${df['SalePrice'].max():,}")
print(f"   Missing   : {df.isnull().sum().sum()} cells")
