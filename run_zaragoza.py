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
N_CHECK = 30  # buildings per group in the field check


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

    # New buildings are often finished but not lived in yet, so they would flatter the model.
    old = df[df.year_built < zgz.NEW_SINCE].reset_index(drop=True)
    old["predicted"] = predict_elsewhere(old)
    rows = []
    for name, d in {"all": old, "blocks of 5+ homes": old[old.homes >= 5]}.items():
        b = d.homes_unregistered.sum() / d.homes.sum()
        for n in (1000, 5000):
            p, simple = share_in_top(d, d.predicted, n), share_in_top(d, -d.year_built, n)
            rows.append({"set": name, "top_homes": n, "average": b, "model": p, "oldest_first": simple,
                         "lift_model": p / b, "lift_oldest_first": simple / b})
    OUT.mkdir(exist_ok=True)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUT / "zaragoza_unregistered.csv", index=False)
    print(table.to_string(index=False))

    df["in_actur"] = zgz.inside(df, BOUNDARY)
    # In small buildings everybody can be unregistered by coincidence; from about 4 homes up,
    # something affects the whole building (see docs/REPORT.md).
    df["grade"] = np.select([df.homes >= 4, df.homes >= 2], ["A", "B"], "C")
    columns = ["address", "homes", "homes_unregistered", "share_unregistered", "year_built", "floors",
               "top_floor_with_residents", "area_m2", "certificates_since_2024", "block_unregistered_2013",
               "block_unregistered_2025", "id", "lat", "lon"]
    clean = df.doubt == ""
    whole = df[clean & (df.share_unregistered == 1)].sort_values(
        ["grade", "homes", "homes_nearby"], ascending=[True, False, False])
    blocks = df[clean & (df.homes >= 5) & (df.share_unregistered >= 0.4) & (df.share_unregistered < 1)]
    by = ["share_unregistered", "homes_unregistered"]
    blocks = blocks.sort_values(by, ascending=False)
    actur = df[clean & df.in_actur & (df.homes >= 5)].sort_values(by, ascending=False)
    removed = df[~clean & ((df.share_unregistered == 1) | ((df.homes >= 5) & (df.share_unregistered >= 0.4)))]
    for name, d, cols in (("leads_whole_buildings", whole, ["grade", *columns]), ("leads_blocks", blocks, columns),
                          ("leads_actur", actur, columns), ("removed_leads", removed, ["doubt", *columns])):
        d[cols].round(3).to_csv(DATA / f"{name}.csv", index=False)
        print(f"{name}: {len(d):,} buildings, {int(d.homes_unregistered.sum()):,} homes with nobody registered")
    print(whole.groupby("grade").homes.agg(buildings="size", homes="sum").to_string())

    # Blind check sheet. One-home buildings stay out until the data-protection review is done.
    shared = df[df.homes >= 2]
    groups = {"whole": whole[whole.homes >= 2], "blocks": blocks}
    picks = [d.sample(N_CHECK, random_state=0).assign(arm=arm) for arm, d in groups.items()]
    picks.append(shared.drop(pd.concat(picks).index).sample(N_CHECK, random_state=0).assign(arm="random"))
    sheet = pd.concat(picks).sample(frac=1, random_state=1).reset_index(drop=True)
    sheet.insert(0, "check_id", sheet.index + 1)
    sheet[["check_id", "arm", "id"]].to_csv(DATA / "check_key.csv", index=False)
    sheet[["check_id", "address", "homes"]].assign(homes_checked="", homes_empty="").to_csv(
        DATA / "field_check_sheet.csv", index=False)


if __name__ == "__main__":
    main()
