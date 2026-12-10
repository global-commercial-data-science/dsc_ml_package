from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")


def mixed_frame(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Mixed-type frame resembling the kickcars sample: numerics with gaps, categoricals, dates, an ID."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "RefId": np.arange(1000, 1000 + n),
        "VehOdo": rng.normal(70000, 15000, n).round(),
        "VehBCost": rng.lognormal(8.8, 0.3, n).round(2),
        "MMRAcquisitionAuctionAveragePrice": rng.normal(6000, 1500, n),
        "VehicleAge": rng.integers(1, 10, n),
        "Make": rng.choice(["CHEVROLET", "DODGE", "FORD", "CHRYSLER", "PONTIAC", "KIA"], n, p=[.3, .2, .2, .15, .1, .05]),
        "Color": rng.choice(["SILVER", "WHITE", "BLUE", "GREY", "BLACK", "RED", "GOLD"], n),
        "VNZIP1": rng.choice([f"{z:05d}" for z in rng.integers(10000, 99999, 60)], n),
        "Transmission": rng.choice(["AUTO", "MANUAL"], n, p=[.95, .05]),
        "PurchDate": pd.to_datetime("2009-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D"),
        "Constant": "X",
        "Sparse": np.where(rng.random(n) < 0.8, np.nan, rng.normal(size=n)),
    })
    df.loc[rng.random(n) < 0.1, "VehOdo"] = np.nan
    df.loc[rng.random(n) < 0.05, "Color"] = None
    logit = (-2 + 0.00003 * (df["VehOdo"].fillna(70000) - 70000) + 0.35 * (df["VehicleAge"] - 5)
             + (df["Make"] == "KIA") * 1.2 - 0.0002 * (df["MMRAcquisitionAuctionAveragePrice"] - 6000))
    df["IsBadBuy"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df["Price"] = 5000 + 0.6 * df["MMRAcquisitionAuctionAveragePrice"] - 300 * df["VehicleAge"] + rng.normal(0, 500, n)
    df["Segment3"] = pd.cut(df["VehBCost"], 3, labels=["low", "mid", "high"]).astype(str)
    return df


@pytest.fixture
def df() -> pd.DataFrame:
    return mixed_frame()


@pytest.fixture
def X(df) -> pd.DataFrame:
    return df.drop(columns=["IsBadBuy", "Price", "Segment3"])


FAST = dict(n_trials=3, n_splits=3, n_jobs=1)
