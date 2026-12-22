"""Which kind of flat is nobody's main home? From Spain's 2021 census.

INE publishes an anonymous sample of homes with size, age and floors, and whether each one is a
main home. It does not say whether the others are empty or second homes; only the 2011 file does.
Source: INE, Censos de Poblacion y Viviendas 2021, microdatos de viviendas (www.ine.es).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

SIZES = [40, 50, 60, 70, 80, 90, 110, 140]  # m2
DECADES = [1941, 1951, 1961, 1971, 1981, 1991, 2001]


def flats(raw, province: str = "50", town: str = "297") -> pd.DataFrame:
    """Flats of one town: m2, year_built, floors, not_main (1 = nobody's main home)."""
    parts = []
    for c in pd.read_csv(raw, sep="\t", dtype=str, chunksize=500_000):
        c.columns = c.columns.str.strip()
        parts.append(c[(c.CPRO.str.strip() == province) & (c.CMUN.str.strip() == town)])
    c = pd.concat(parts)
    number = lambda name: pd.to_numeric(c[name].str.strip(), errors="coerce")
    d = pd.DataFrame({"m2": number("SUPERF"), "year_built": number("ANOCO"), "floors": number("PLANTAS_sr"),
                      "not_main": 1 - number("TIPO_VIV"), "kind": number("TIPO_EDIF")})
    return d[d.kind == 3].drop(columns="kind").dropna().reset_index(drop=True)


def table(d: pd.DataFrame) -> pd.DataFrame:
    """Share of flats that are nobody's main home, by age and size."""
    built = pd.cut(d.year_built, [0, 1960, 1980, 2021], labels=["to 1960", "1961-80", "1981-2020"])
    size = pd.cut(d.m2, [0, 40, 50, 60, 70, 80, 90, 110, 140, 10_000],
                  labels=["to 40", "40-50", "50-60", "60-70", "70-80", "80-90", "90-110", "110-140", "over 140"])
    group = d.groupby([built.rename("built"), size.rename("m2")], observed=True).not_main
    return group.agg(flats="size", not_main="mean").reset_index()


def _design(m2, year_built, floors) -> np.ndarray:
    m2, year, floors = (np.asarray(v, float) for v in (m2, year_built, floors))
    size = np.eye(len(SIZES) + 1)[np.digitize(m2, SIZES)]
    newer = np.clip((year - 1955) / 30, 0, 1)[:, None]  # size matters more in newer buildings
    floors = np.clip(floors, 2, 10)
    return np.c_[size, size * newer, np.eye(len(DECADES) + 1)[np.digitize(year, DECADES)], floors <= 3, floors == 4, floors >= 8]


def not_main(d: pd.DataFrame, m2, year_built, floors) -> np.ndarray:
    """Expected share of flats like these that are nobody's main home."""
    model = LogisticRegression(max_iter=2000).fit(_design(d.m2, d.year_built, d.floors), d.not_main)
    return model.predict_proba(_design(m2, year_built, floors))[:, 1]
