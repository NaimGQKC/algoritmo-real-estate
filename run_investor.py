"""Investor leads: whole buildings with nobody registered, and small groups of them side by side.

Also tests two ideas: do such buildings get demolished or rebuilt later, and does a fresh
energy certificate point to a house where nobody was registered?
"""
import pathlib

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from emptyhomes.adapters import zaragoza as zgz
from emptyhomes.adapters import zaragoza_planning as planning

DATA = pathlib.Path("data/zaragoza")
REGISTER = pd.Timestamp("2024-01-01")
NEW = ["Proyecto Nueva Construcción", "Obra Terminada", "Proyecto Reforma"]


def metres(df):
    return np.c_[df.lon * 83000, df.lat * 111000]


def side_by_side(df, reach: float = 25) -> np.ndarray:
    """Group number per building: buildings within `reach` metres of each other share one."""
    pairs = cKDTree(metres(df)).query_pairs(reach, output_type="ndarray")
    links = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(df),) * 2)
    return connected_components(links, directed=False)[1]


def ratio(real, expected, rounds=2000):
    real, expected = np.asarray(real, float), np.asarray(expected, float)
    pick = np.random.default_rng(0).integers(0, len(real), (rounds, len(real)))
    low, high = np.percentile(real[pick].mean(1) / expected[pick].mean(1), [2.5, 97.5])
    return {"n": len(real), "share": real.mean(), "expected": expected.mean(),
            "times": real.mean() / expected.mean(), "low": low, "high": high}


def later_projects(df, certificates) -> pd.DataFrame:
    """Demolished, ruined, rebuilt or renovated since 2024, against buildings of the same size and age."""
    found = planning.outcomes(DATA, planning.download(DATA, since="2024-01"))
    ids = {i for r in found.itertuples() for i in r.ids.split("|")}
    ids |= set(certificates[(certificates.date >= REGISTER) & certificates.estadoedi.isin(NEW)].id)
    df = df.assign(hit=df.id.isin(ids))
    group = (pd.cut(df.homes, [0, 1, 3, 9, 9999]).astype(str)
             + pd.cut(df.year_built, [0, 1920, 1940, 1960, 1980, 3000]).astype(str))
    df["expected"] = group.map(df.groupby(group).hit.mean())
    empty = df.share_unregistered == 1
    return pd.DataFrame([{"test": f"later project: {name}", **ratio(df.hit[m], df.expected[m])} for name, m in {
        "1 home, nobody registered": empty & (df.homes == 1),
        "2-3 homes, nobody registered": empty & df.homes.between(2, 3),
        "4+ homes, nobody registered": empty & (df.homes >= 4),
        "4+ homes, 40-99% unregistered": df.share_unregistered.between(.4, .999) & (df.homes >= 4)}.items()])


def fresh_certificate(df, certificates) -> pd.DataFrame:
    """One-home buildings only, where the register gives the answer for the exact home.

    Expected = the 10 nearest houses of a similar age without any certificate.
    """
    house = df[df.homes == 1]
    c = certificates[certificates.tipoedi.isin(["Unifamiliar", "Bloque: Vivienda individual", "Edificio completo"])]
    plain = house[~house.id.isin(c.id)]
    years, rows = (c.date - REGISTER).dt.days / 365.25, []
    for name, m in {"0-2 years after the register": years.between(0, 2),
                    "0-2 years before the register": years.between(-2, 0, inclusive="left")}.items():
        h = house[house.id.isin(c[m].id)]
        away = np.linalg.norm(metres(h)[:, None] - metres(plain)[None], axis=2)
        away[np.abs(h.year_built.values[:, None] - plain.year_built.values) > 25] = np.inf
        near = np.argsort(away, axis=1)[:, :10]
        ok = np.take_along_axis(away, near, 1).max(1) < 1500
        rows.append({"test": f"certificate {name}: nobody registered",
                     **ratio(h.homes_unregistered[ok], plain.homes_unregistered.values[near].mean(1)[ok])})
    return pd.DataFrame(rows)


def leads() -> pd.DataFrame:
    d = pd.read_csv(DATA / "leads_whole_buildings.csv")
    d = d[d.status.ne("project under way")].reset_index(drop=True)
    d["site"] = side_by_side(d)
    d["buildings_side_by_side"] = d.groupby("site").id.transform("size")
    d["site_homes"] = d.groupby("site").homes.transform("sum")
    d["built_m2"] = (d.homes * d.area_m2).round()
    d["on_market_since_2024"] = d.certificates_since_2024 > 0
    d["official_sign"] = d.clues.notna() | d.neighbours_say.notna()
    d["type"] = np.select([d.homes >= 4, d.buildings_side_by_side >= 3], ["whole building", "side by side"], "")
    d = d[d.type != ""].sort_values(["type", "official_sign", "homes"], ascending=[False, False, False])
    return d[["type", "address", "homes", "built_m2", "year_built", "floors", "official_sign", "clues", "last_clue_date",
              "neighbours_say", "on_market_since_2024", "site", "buildings_side_by_side", "site_homes", "id", "lat", "lon"]]


def main():
    zgz.download(DATA)
    df = zgz.load(DATA)
    df = df[df.is_normal_home & df.share_unregistered.notna() & (df.year_built < 2012)].reset_index(drop=True)
    c = pd.read_csv(DATA / "certificates.csv", low_memory=False)
    c = c[c.munic == "ZARAGOZA"].assign(id=lambda x: x.refcatastral.astype(str).str[:14],
                                        date=lambda x: pd.to_datetime(x.fec_emision, errors="coerce"))
    tests = pd.concat([later_projects(df, c), fresh_certificate(df, c)]).round(4)
    print(tests.to_string(index=False))
    tests.to_csv("results/zaragoza_investor.csv", index=False)

    d = leads()
    d.to_csv(DATA / "leads_investor_buildings.csv", index=False)
    for kind, g in d.groupby("type"):
        print(f"{kind}: {len(g)} buildings, {g.homes.sum()} homes, {g.site.nunique()} sites, "
              f"{g.official_sign.sum()} with an official or neighbour sign, {g.on_market_since_2024.sum()} certified since 2024")


if __name__ == "__main__":
    main()
