"""Public monthly demand series used in the benchmarks."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
DATASETS = {
    # name: (file, value column, seasonal period, description)
    "airline": ("airline-passengers.csv", "Passengers", 12, "International airline passengers, thousands, 1949-1960"),
    "car_sales": ("monthly-car-sales.csv", "Sales", 12, "Monthly car sales in Quebec, 1960-1968"),
}


def load(name: str, folder: Path = Path("data/raw")) -> tuple[pd.Series, int]:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    file, col, period, _ = DATASETS[name]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / file
    if not path.exists():
        urllib.request.urlretrieve(BASE + file, path)
    df = pd.read_csv(path)
    s = pd.Series(df[col].astype(float).to_numpy(), index=pd.PeriodIndex(df.iloc[:, 0], freq="M"), name=name)
    return s, period
