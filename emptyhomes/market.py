"""Which buildings are likely to have a flat come to market soon?

You need an energy certificate to sell or let a home, and Aragón publishes them flat by flat.
So a flat's certificate date tells us roughly when it was put on the market. The model learns
from older certificates only, and is tested on what came to market afterwards.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["homes", "year_built", "area_m2", "floors", "turnover_nearby", "last_year", "years_2_3", "years_4_6"]
BULK = 4  # this many flats of one building certified on the same day: one owner, not a normal sale


def flat_certificates(path) -> pd.DataFrame:
    """One row per certified flat and date: flat, id (building), date, door."""
    c = pd.read_csv(path, low_memory=False)
    c = c[c.tipoedi.str.contains("Vivienda individual", na=False)]
    c = pd.DataFrame({"flat": c.refcatastral.fillna("").str.replace(r"/\d+$", "", regex=True),
                      "date": pd.to_datetime(c.fec_emision, errors="coerce"), "address": c.direccion.fillna("")})
    c = c[(c.flat.str.len() == 20) & c.date.notna()].drop_duplicates(["flat", "date"])
    c["id"] = c.flat.str[:14]
    c["door"] = c.address.str.extract(r"((?:Es:|Pl:|Pt:).*)$")[0].str.replace(r"\s+", " ", regex=True).str.strip()
    return c[c.groupby(["id", "date"]).flat.transform("size") < BULK].drop(columns="address")


def features(df: pd.DataFrame, certificates: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """Everything known about each building on a given day. Nothing dated later is used."""
    years = (today - certificates.date).dt.days / 365.25
    x = df[["homes", "year_built", "area_m2", "floors"]].astype(float).copy()
    for name, low, high in (("last_year", 0, 1), ("years_2_3", 1, 3), ("years_4_6", 3, 6)):
        seen = certificates[(years > low) & (years <= high)].drop_duplicates("flat").id.value_counts()
        x[name] = (df.id.map(seen).fillna(0) / df.homes).clip(0, 1)
    xy = np.c_[df.lon, df.lat] * [83_300, 111_300]
    sold, homes = (x.last_year + x.years_2_3).to_numpy() * df.homes.to_numpy(), df.homes.to_numpy()
    x["turnover_nearby"] = [(sold[i].sum() - sold[j]) / max(homes[i].sum() - homes[j], 1)
                            for j, i in enumerate(cKDTree(xy).query_ball_point(xy, 200))]
    return x[FEATURES]


def came_to_market(df, certificates, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    """Flats per building certified after start and up to end."""
    new = certificates[(certificates.date > start) & (certificates.date <= end)]
    return np.minimum(df.id.map(new.drop_duplicates("flat").id.value_counts()).fillna(0), df.homes).to_numpy()


def fit(x: pd.DataFrame, came: np.ndarray, homes) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.05, max_iter=150,
                                          min_samples_leaf=100, l2_regularization=5, random_state=0)
    return model.fit(x, came / np.asarray(homes), sample_weight=homes)


def train(df, certificates, today: pd.Timestamp, months: int = 18, windows: int = 1, extra=None) -> HistGradientBoostingRegressor:
    """Learn from the last period (or periods) before today.

    One is the default: more history ranks the whole city a little better, but not the family blocks
    (results/zaragoza_family_periods.csv)."""
    x, came = [], []
    for i in range(windows):
        end = today - pd.DateOffset(months=months * i)
        start = end - pd.DateOffset(months=months)
        f = features(df, certificates, start)
        x.append(f if extra is None else f.join(extra))
        came.append(came_to_market(df, certificates, start, end))
    level = [c.sum() for c in came]  # busy and quiet periods count the same
    came = [c * level[0] / max(n, 1) for c, n in zip(came, level)]
    return fit(pd.concat(x), np.concatenate(came), np.tile(df.homes, windows))
