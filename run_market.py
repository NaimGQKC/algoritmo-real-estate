"""Backtest the market model: learn from the past, predict the following 18 months."""
import pathlib

import numpy as np
import pandas as pd

from emptyhomes import market
from emptyhomes.adapters import zaragoza as zgz

DATA, OUT = pathlib.Path("data/zaragoza"), pathlib.Path("results")
MONTHS = 18


def blocks(folder=DATA) -> pd.DataFrame:
    df = zgz.load(folder)
    return df[df.is_normal_home & (df.homes >= 5) & (df.year_built < zgz.NEW_SINCE)].reset_index(drop=True)


def main():
    df, certificates = blocks(), market.flat_certificates(DATA / "certificates.csv")
    end = certificates.date.max()
    test_day = end - pd.DateOffset(months=MONTHS)
    train_day = test_day - pd.DateOffset(months=MONTHS)
    model = market.fit(market.features(df, certificates, train_day),
                       market.came_to_market(df, certificates, train_day, test_day), df.homes)
    x = market.features(df, certificates, test_day)
    came, homes = market.came_to_market(df, certificates, test_day, end), df.homes.to_numpy()
    base = came.sum() / homes.sum()
    print(f"learned up to {test_day:%Y-%m}, tested {test_day:%Y-%m} to {end:%Y-%m}: "
          f"{int(came.sum()):,} of {homes.sum():,} flats came to market ({base:.2%})")
    rows, noise = [], np.random.default_rng(0).random(len(df)) * 1e-9
    for name, score in {"model": model.predict(x), "recent turnover in the building": x.last_year + x.years_2_3,
                        "turnover nearby": x.turnover_nearby, "share unregistered": df.share_unregistered}.items():
        order = np.argsort(-(np.asarray(score) + noise))
        for n in (5_000, 15_000, 30_000):
            i = order[np.cumsum(homes[order]) <= n]
            share = came[i].sum() / homes[i].sum()
            rows.append({"ranked_by": name, "top_flats": n, "came_to_market": share, "times_average": share / base})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUT / "zaragoza_market.csv", index=False)
    print(table.pivot(index="ranked_by", columns="top_flats", values="times_average").round(2).to_string())

    # Do buildings with more unregistered homes sell more, against similar buildings?
    alike = (pd.cut(df.homes, [4, 8, 15, 30, 9999]).astype(str) + pd.cut(df.area_m2, [0, 60, 80, 120, 301]).astype(str)
             + pd.cut(df.year_built, [0, 1950, 1965, 1980, 2000, 2021]).astype(str))
    d = pd.DataFrame({"came": came, "homes": homes, "alike": alike})
    total = d.groupby("alike")[["came", "homes"]].sum()
    d["expected"] = d.alike.map(total.came / total.homes) * d.homes
    d["share_unregistered"] = pd.cut(df.share_unregistered, [-1, .1, .2, .3, .4, .6, 1],
                                     labels=["0-10%", "10-20%", "20-30%", "30-40%", "40-60%", "60-100%"])
    g = d.groupby("share_unregistered", observed=True).agg(buildings=("homes", "size"), homes=("homes", "sum"),
                                                          came=("came", "sum"), expected=("expected", "sum"))
    g["times_similar_buildings"] = g.came / g.expected
    rng, draws = np.random.default_rng(0), []
    for _ in range(300):
        s = d.iloc[rng.integers(0, len(d), len(d))].groupby("share_unregistered", observed=True)[["came", "expected"]].sum()
        draws.append(s.came / s.expected)
    g["low"], g["high"] = np.percentile(draws, [2.5, 97.5], axis=0)
    g.round(3).to_csv(OUT / "zaragoza_market_by_register.csv")
    print(g.round(2).to_string())


if __name__ == "__main__":
    main()
