"""Name the exact flats where nobody is registered.

The city publishes the highest floor with registered residents in each building. Energy
certificates name single flats with their floor and door. A certified flat above the highest
resident floor therefore has nobody registered, and in a building with no residents every flat does.

"Nobody registered" is still not proof of empty: someone may live there without registering.
"""
import numpy as np
import pandas as pd

LOW = 0.2  # below this share of unregistered homes, most hits are floor-numbering mistakes


def flats(path) -> pd.DataFrame:
    """Latest certificate of every certified flat: flat, id (building), date, m2, floor, door."""
    c = pd.read_csv(path, low_memory=False)
    c = c[c.tipoedi.str.contains("Vivienda individual", na=False)]
    where = c.direccion.fillna("")
    part = lambda tag: where.str.extract(rf"\b{tag}: ?([^ ]+)")[0]
    c = pd.DataFrame({"flat": c.refcatastral.fillna("").str.replace(r"/\d+$", "", regex=True),
                      "date": pd.to_datetime(c.fec_emision, errors="coerce"),
                      "flat_m2": pd.to_numeric(c.superficie, errors="coerce"),
                      "stair": part("Es"), "floor_text": part("Pl"), "door": part("Pt")})
    c = c[(c.flat.str.len() == 20) & c.date.notna()].sort_values("date").drop_duplicates("flat", keep="last")
    c["id"] = c.flat.str[:14]
    c["floor"] = pd.to_numeric(c.floor_text.where(c.floor_text.str.fullmatch(r"\d+", na=False)), errors="coerce")
    return c


def nobody_registered(flat: pd.DataFrame, buildings: pd.DataFrame) -> pd.DataFrame:
    """Certified flats where nobody is registered, with the reason."""
    j = flat.merge(buildings, on="id")
    none = j.share_unregistered >= 0.9999
    above = (j.floor > j.top_floor_with_residents) & ~none
    # More flats above the line than unregistered homes: the floor numbers do not match.
    fits = above.groupby(j.id).transform("sum") <= j.homes_unregistered
    j["reason"] = np.select([none, above & fits], ["nobody registered in the building", "above the top resident floor"], "")
    return j[j.reason != ""]


def reliability(flat: pd.DataFrame, buildings: pd.DataFrame) -> pd.DataFrame:
    """How often is a hit just a numbering mistake?

    In buildings where everyone is registered no flat can be above the top resident floor, so
    the hits there are all mistakes. Assume the same mistake rate everywhere.
    """
    j = flat.merge(buildings, on="id")
    j["hit"] = j.floor > j.top_floor_with_residents
    b = j[j.top_floor_with_residents.notna()].groupby("id").agg(hit=("hit", "any"), flats=("hit", "sum"),
                                                              share=("share_unregistered", "first"))
    mistakes = b.hit[b.share < 0.05].mean()
    b["unregistered"] = pd.cut(b.share, [-1, .05, .1, LOW, .3, .4, .6, .9999],
                               labels=["0-5%", "5-10%", "10-20%", "20-30%", "30-40%", "40-60%", "60%+"])
    t = b.groupby("unregistered", observed=True).agg(buildings=("hit", "size"), with_hit=("hit", "mean"), flats=("flats", "sum"))
    t["share_right"] = (1 - mistakes / t.with_hit).clip(0, 1)
    return t.reset_index()
