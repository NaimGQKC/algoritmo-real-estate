"""What kind of home tends to be empty? Learned from Spain's 2011 census.

INE publishes an anonymous sample of homes that says whether each one was lived in, a second home
or empty, with the building's age, floors and number of homes. Source: INE, Censo de Poblacion y
Viviendas 2011, microdatos de viviendas y edificios (www.ine.es). `census_zaragoza.csv` is a
summary for Zaragoza city; `summarise()` rebuilds it from the unpacked INE file.

The census gives the pattern (which homes). The level (how many) comes from INE's 2020 count of
homes with no electricity use, because 2011 was the bottom of the housing crash.
"""
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

TABLE = pathlib.Path(__file__).with_name("census_zaragoza.csv")
STAYS_EMPTY = 0.75  # per year. Bilbao: 50% of the 2016 list was still there in 2018. Santiago: 78% after one year
EMPTY_2020 = 15_792  # homes in Zaragoza with (almost) no electricity use, INE 2020
DECADES = [1941, 1951, 1961, 1971, 1981, 1991, 2001]  # year built below 1941 is decade 0, and so on
HOMES = [5, 10, 20, 30, 40, 70]


def summarise(raw: pathlib.Path, province: int = 50, town: int = 297) -> pd.DataFrame:
    """Weighted homes per decade, floors, building size and use, for buildings of 4 or more homes."""
    data = raw.read_bytes()
    lines = np.frombuffer(data, dtype="S1").reshape(-1, data.index(b"\n") + 1)
    lines = lines[(lines[:, :5] == np.array(list(f"{province:02d}{town:03d}"), dtype="S1")).all(axis=1)]

    def column(first, last):
        text = np.ascontiguousarray(lines[:, first - 1:last]).view(f"S{last - first + 1}").ravel()
        return pd.to_numeric(pd.Series(np.char.strip(text).astype(str)), errors="coerce")
    d = pd.DataFrame({"weight": column(6, 19), "use": column(20, 20), "floors": column(32, 33),
                      "size": column(36, 37), "built": column(38, 39)}).dropna()
    d = d[d["size"] >= 4]
    d["decade"] = np.searchsorted([4, 5, 6, 7, 8, 9, 10], d.built)
    d["size"] = (d["size"] - 4).clip(0, 6)
    d["use"] = d.use.map({1: "lived_in", 2: "second_home", 3: "empty"})
    t = d.pivot_table(index=["decade", "floors", "size"], columns="use", values="weight", aggfunc="sum", fill_value=0)
    return t.round(1).join(d.groupby(["decade", "floors", "size"]).weight.size().rename("sample")).reset_index()


def _design(decade, floors, size) -> np.ndarray:
    decade, floors, size = map(np.asarray, (decade, floors, size))
    floors = np.clip(floors, 2, 10)
    columns = [decade == i for i in range(8)] + [floors <= 3, floors == 4, floors == 5, (floors >= 6) & (floors <= 7)]
    return np.column_stack(columns + [size == i for i in range(7)] + [(decade <= 3) & (floors >= 6)]).astype(float)


def _buildings(df: pd.DataFrame) -> np.ndarray:
    # New homes stood unsold in 2011. That says nothing about today, so treat them like the 1990s.
    decade = np.minimum(np.digitize(df.year_built, DECADES), 6)
    return _design(decade, df.floors.fillna(df.floors.median()) - 1, np.digitize(df.homes, HOMES))


def empty_like_2011(df: pd.DataFrame, table: pd.DataFrame | None = None) -> np.ndarray:
    """Share of homes that were empty in 2011 in buildings like these."""
    t = pd.read_csv(TABLE) if table is None else table
    x, total = _design(t.decade, t.floors, t["size"]), t[["lived_in", "second_home", "empty"]].sum(axis=1)
    scale = t["sample"].sum() / total.sum()
    model = LogisticRegression(max_iter=500).fit(np.r_[x, x], np.r_[np.ones(len(t)), np.zeros(len(t))],
                                                 np.r_[t["empty"], total - t["empty"]] * scale)
    return model.predict_proba(_buildings(df))[:, 1]


def chance_empty(df: pd.DataFrame, level: float = EMPTY_2020) -> np.ndarray:
    """If nobody is registered in a home, how likely is it to be really empty? A careful estimate.

    Compares how many homes are empty with how many are unregistered in the same kind of building.
    """
    empty, x = empty_like_2011(df), _buildings(df)
    known = df.share_unregistered.notna().to_numpy()
    y, w = df.share_unregistered[known].to_numpy(), df.homes[known].to_numpy()
    share = LogisticRegression(max_iter=500).fit(np.r_[x[known], x[known]], np.r_[np.ones(len(y)), np.zeros(len(y))],
                                                 np.r_[y * w, (1 - y) * w] / w.mean())
    ratio = empty / share.predict_proba(x)[:, 1]
    ratio *= level / np.nansum(ratio * df.homes_unregistered)
    return np.clip(ratio, 0.02, 0.9)


def chance_today(chance, years: float, average: float = 0.05):
    """The register is old. A named flat that was empty may have filled since, and the other way round.

    `average` is the share of all homes that are empty: the chance for a flat that was lived in back then.
    Only for single named flats. In a whole block one flat fills while another empties.
    """
    still = STAYS_EMPTY ** years
    return chance * still + (1 - chance * still) * average * (1 - still)


def learn(chance: np.ndarray, was_empty: np.ndarray, trust: float = 5) -> float:
    """How much to raise or lower the chances after real visits. 1 means no change.

    `trust` is how many expected empty homes the starting estimate counts for.
    """
    return (trust + np.sum(was_empty)) / (trust + np.sum(chance))
