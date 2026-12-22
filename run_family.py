"""Leads for an agent who sells single flats to families, plus a list for investor buyers.

Run run_zaragoza.py first. Writes leads_family.csv, leads_investor.csv and field_app.html
to data/zaragoza/ (never to git: they contain addresses).
"""
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from emptyhomes import market
from emptyhomes.adapters import zaragoza_complaints as complaints
from run_market import DATA, MONTHS, OUT, blocks

STOPS = 10  # blocks per walk
TEMPLATE = pathlib.Path("emptyhomes/field_app.html")


def is_family(df: pd.DataFrame) -> pd.Series:
    """Ordinary blocks with family-size flats and some, but not most, homes unregistered.

    Above 60% unregistered, buildings sell far less than similar ones (see run_market.py).
    """
    return (df.area_m2 >= 65) & (df.year_built >= 1950) & df.share_unregistered.between(0.2, 0.6)


def walks(df: pd.DataFrame, stops: int = STOPS, reach: float = 700) -> pd.Series:
    """Group blocks into walks: start from the best one left, add its nearest neighbours."""
    xy = np.c_[df.lon, df.lat] * [83_300, 111_300]
    tree, walk, number = cKDTree(xy), np.zeros(len(df), int), 0
    for i in np.argsort(-df.score.to_numpy()):
        if walk[i]:
            continue
        near = [j for j in tree.query(xy[i], k=min(len(df), 200), distance_upper_bound=reach)[1]
                if j < len(df) and not walk[j]][:stops]
        number += 1
        walk[near] = number
    walk = pd.Series(walk, index=df.index)
    order = df.score.groupby(walk).sum().rank(ascending=False, method="first").astype(int)
    return walk.map(order)


def walking_order(d: pd.DataFrame) -> pd.DataFrame:
    """Go from one block to the nearest one not yet visited."""
    xy, left = np.c_[d.lon, d.lat] * [83_300, 111_300], list(range(len(d)))
    path = [left.pop(int(np.argmin(xy[:, 0])))]
    while left:
        path.append(left.pop(int(np.argmin(np.hypot(*(xy[left] - xy[path[-1]]).T)))))
    return d.iloc[path]


def backtest(df: pd.DataFrame, came, predicted) -> pd.DataFrame:
    """Flats that came to market in the 18 months after the model stopped learning."""
    d, rows = df.assign(came=came, predicted=predicted), []
    size = d[(d.area_m2 >= 65) & (d.year_built >= 1950)]
    chosen = d[is_family(d)]
    for name, g in {"all blocks": d, "family-size blocks": size,
                    "family-size, under 10% unregistered": size[size.share_unregistered < 0.1],
                    "family-size, 20-60% unregistered": chosen,
                    "the same, best 30% by model (our list)": chosen[chosen.predicted >= chosen.predicted.quantile(0.7)],
                    }.items():
        rows.append({"group": name, "blocks": len(g), "flats": int(g.homes.sum()),
                     "came_to_market": g.came.sum() / g.homes.sum()})
    return pd.DataFrame(rows).round(4)


def main():
    df, certificates = blocks(), market.flat_certificates(DATA / "certificates.csv")
    today = certificates.date.max()
    past = today - pd.DateOffset(months=MONTHS)
    older = past - pd.DateOffset(months=MONTHS)
    train = lambda start, end: market.fit(market.features(df, certificates, start),
                                          market.came_to_market(df, certificates, start, end), df.homes)
    table = backtest(df, market.came_to_market(df, certificates, past, today),
                     train(older, past).predict(market.features(df, certificates, past)))
    table.to_csv(OUT / "zaragoza_family_backtest.csv", index=False)
    print(table.to_string(index=False))

    df["chance"] = train(past, today).predict(market.features(df, certificates, today))
    df["sells"] = df.chance / np.average(df.chance, weights=df.homes)
    evidence = pd.read_csv(DATA / "evidence.csv", index_col="id")
    df = df.join(evidence, on="id").join(complaints.reports(DATA), on="id")
    run_down = df.clues.notna() | df.neighbours_say.isin(["whole", "squat"])

    # Flats sold, let or advertised since 2024: somebody has probably just moved in, or an agent has it.
    recent = certificates[certificates.date >= "2024-01-01"].sort_values("date").drop_duplicates("flat", keep="last")
    df["doors_to_skip"] = df.id.map(recent.groupby("id").door.agg(lambda s: "; ".join(sorted(s.dropna())))).fillna("")
    top = (df.floors - df.top_floor_with_residents) >= 4  # 1-2 is normal even in full blocks
    df["check_first"] = np.where(top, "top floors", "")

    ok = (df.doubt == "") & ~run_down & df.address.notna()
    family = df[ok & is_family(df)]
    family = family[family.chance >= family.chance.quantile(0.7)].copy()
    family["score"] = family.chance * family.homes_unregistered
    family["walk"] = walks(family)
    family = pd.concat([walking_order(g) for _, g in family.groupby("walk")])

    # Investors: small flats in blocks that sell, or a whole building with nobody registered.
    small = df[ok & (df.area_m2 < 60) & df.share_unregistered.between(0.3, 0.6)]
    small = small[small.chance >= small.chance.quantile(0.7)].assign(why="small flats, active market")
    review = DATA / "hand_review.csv"
    dropped = set(pd.read_csv(review).query("verdict == 'drop'").id) if review.exists() else set()
    sellable = pd.read_csv(DATA / "leads_whole_buildings.csv")
    sellable = sellable[sellable.grade.isin(["A", "B"]) & sellable.clues.isna() & sellable.neighbours_say.isna()
                        & (sellable.year_built >= 1960) & ~sellable.id.isin(dropped)].assign(why="whole building, nobody registered")
    best = pd.read_csv(DATA / "leads_best.csv").assign(why="run-down building")
    whole = pd.concat([best, sellable]).drop_duplicates("id")
    investor = pd.concat([whole, small.sort_values("chance", ascending=False)]).reset_index(drop=True)

    shown = ["address", "homes", "homes_unregistered", "area_m2", "year_built", "sells", "check_first", "doors_to_skip"]
    family[["walk", *shown, "id", "lat", "lon"]].round(5).to_csv(DATA / "leads_family.csv", index=False)
    investor[["why", *shown, "note", "id", "lat", "lon"]].round(5).to_csv(DATA / "leads_investor.csv", index=False)

    def rows(d, kind):
        return [{"id": r.id, "kind": kind, "walk": int(getattr(r, "walk", 0) or 0), "address": " / ".join(r.address.title().split(" / ")[:2]),
                 "homes": int(r.homes), "blank": int(r.homes_unregistered), "m2": round(r.area_m2), "year": int(r.year_built),
                 "sells": None if pd.isna(r.sells) else round(r.sells, 1), "top": r.check_first == "top floors",
                 "skip": r.doors_to_skip if isinstance(r.doors_to_skip, str) else "", "why": getattr(r, "why", ""),
                 "note": n if isinstance(n := getattr(r, "note", ""), str) else ""} for r in d.itertuples()]
    data = json.dumps(rows(family, "family") + rows(investor, "investor"), ensure_ascii=False).replace("<", "\\u003c")
    (DATA / "field_app.html").write_text(TEMPLATE.read_text().replace("/*LEADS*/[]", data))
    print(f"family: {len(family)} blocks, {int(family.homes_unregistered.sum()):,} unregistered flats, {family.walk.max()} walks, "
          f"{(family.check_first != '').sum()} with top floors to check first")
    print(investor.why.value_counts().to_string())


if __name__ == "__main__":
    main()
