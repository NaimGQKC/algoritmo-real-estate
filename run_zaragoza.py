"""Ranked leads for Zaragoza, and a test of whether the idea carries to other cities."""
import pathlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from emptyhomes.adapters import zaragoza as zgz

DATA = pathlib.Path("data/zaragoza")
BOUNDARY = pathlib.Path("reference/actur_boundary.json")
OUT = pathlib.Path("results")
# Facts the national property registry (Catastro) has for every city in Spain.
REGISTRY_FACTS = ["year_built", "year_reformed", "floors", "homes", "area_m2", "homes_nearby", "age_nearby"]
N_CHECK = 60


def share_in_top(df, score, n_homes):
    """Share of homes with nobody registered among the first n_homes by score."""
    d = df.assign(_s=score).sort_values("_s", ascending=False)
    d = d[d.homes.cumsum() <= n_homes]
    return d.homes_unregistered.sum() / d.homes.sum()


def predict_elsewhere(df):
    """Predict each building using only buildings from other 1 km squares."""
    square = (df.lon * 83.16).astype(int).astype(str) + "_" + (df.lat * 111.07).astype(int).astype(str)
    pred = np.zeros(len(df))
    for train, test in GroupKFold(5).split(df, groups=square):
        m = HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=250,
                                          min_samples_leaf=40, random_state=0)
        m.fit(df.iloc[train][REGISTRY_FACTS], df.share_unregistered.iloc[train],
              sample_weight=df.homes.iloc[train])
        pred[test] = m.predict(df.iloc[test][REGISTRY_FACTS])
    return pred


def main():
    zgz.download(DATA)
    everything = zgz.load(DATA)
    df = everything[everything.is_normal_home].reset_index(drop=True)
    base = df.homes_unregistered.sum() / df.homes.sum()
    print(f"city: {everything.homes.sum():,} homes, "
          f"{everything.homes_unregistered.sum() / everything.homes.sum():.1%} with nobody registered")
    print(f"after filtering: {len(df):,} buildings, {df.homes.sum():,} homes, {base:.1%}")

    df["predicted"] = predict_elsewhere(df)
    rows = []
    for name, d in {"all": df, "blocks of 5+ homes": df[df.homes >= 5]}.items():
        b = d.homes_unregistered.sum() / d.homes.sum()
        for n in (500, 1000, 5000):
            p = share_in_top(d, d.predicted, n)
            rows.append({"set": name, "top_homes": n, "average": b,
                         "city_data": share_in_top(d, d.share_unregistered, n),
                         "registry_facts_only": p, "lift_registry_facts_only": p / b})
    OUT.mkdir(exist_ok=True)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUT / "zaragoza_unregistered.csv", index=False)
    print(table.to_string(index=False))

    columns = ["address", "homes", "homes_unregistered", "share_unregistered", "year_built", "floors",
               "top_floor_with_residents", "area_m2", "certificates_since_2024", "id", "lat", "lon"]
    df["in_actur"] = zgz.inside(df, BOUNDARY)
    whole = df[(df.share_unregistered == 1) & (df.certificates_since_2024 == 0)]
    blocks = df[(df.homes >= 5) & (df.share_unregistered >= 0.4) & (df.share_unregistered < 1)]
    actur = df[df.in_actur & (df.homes >= 5)]
    for name, d, by in (("leads_whole_buildings", whole, ["homes", "homes_nearby"]),
                        ("leads_blocks", blocks, ["share_unregistered", "homes_unregistered"]),
                        ("leads_actur", actur, ["share_unregistered", "homes_unregistered"])):
        d.sort_values(by, ascending=False)[columns].round(3).to_csv(DATA / f"{name}.csv", index=False)
        print(f"{name}: {len(d):,} buildings, {int(d.homes_unregistered.sum()):,} homes with nobody registered")

    # Blind check sheet: top buildings mixed with random ones.
    top = pd.concat([whole, blocks]).sort_values("share_unregistered", ascending=False).head(400).sample(
        N_CHECK, random_state=0).assign(arm="top")
    rest = df.drop(top.index).sample(N_CHECK, random_state=0).assign(arm="random")
    sheet = pd.concat([top, rest]).sample(frac=1, random_state=1).reset_index(drop=True)
    sheet.insert(0, "check_id", sheet.index + 1)
    sheet[["check_id", "arm", "id"]].to_csv(DATA / "check_key.csv", index=False)
    sheet[["check_id", "address", "homes"]].assign(homes_checked="", homes_empty="").to_csv(
        DATA / "field_check_sheet.csv", index=False)


if __name__ == "__main__":
    main()
