"""Leads for an agent who sells single flats to families, plus a list for investor buyers.

Run run_zaragoza.py first. Writes leads_exact.csv, leads_family.csv, leads_investor.csv and field_app.html
to data/zaragoza/ (never to git: they contain addresses).
"""
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from emptyhomes import exact, market
from emptyhomes.adapters import ine2011, zaragoza as zgz
from emptyhomes.adapters import zaragoza_complaints as complaints
from run_market import DATA, MONTHS, OUT, blocks

STOPS = 10  # blocks per walk
REGISTER = pd.Timestamp("2024-01-01")  # the per-building register is the 2024 one; no newer one is published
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


def by_period(df: pd.DataFrame, certificates, periods: int = 4) -> pd.DataFrame:
    """Did the family blocks the model liked best sell more than family blocks overall, period after period?"""
    rows, chosen = [], df[is_family(df)]
    for i in range(periods):
        start = certificates.date.max() - pd.DateOffset(months=MONTHS * (i + 1))
        came = market.came_to_market(df, certificates, start, start + pd.DateOffset(months=MONTHS))
        now, row = market.features(df, certificates, start), {"from": f"{start:%Y-%m}"}
        for windows in (1, 2, 3):
            score = pd.Series(market.train(df, certificates, start, MONTHS, windows).predict(now), index=df.index)[chosen.index]
            best = score >= score.quantile(0.7)
            sold = pd.Series(came, index=df.index)[chosen.index]
            row[f"times_all_family_blocks_history_{windows}"] = (sold[best].sum() / chosen.homes[best].sum()) / (sold.sum() / chosen.homes.sum())
        rows.append(row)
    return pd.DataFrame(rows).round(2)


def visits(named: pd.DataFrame) -> float:
    """Raise or lower the chances to fit what was found at the doors (files saved from the page)."""
    files = sorted(DATA.glob("door-results*.csv"))
    if not files:
        return 1.0
    seen = pd.concat([pd.read_csv(f, dtype=str) for f in files]).drop_duplicates("id", keep="last")
    seen = seen[seen.found.isin(["empty", "lived in"])].merge(named[["flat", "chance"]], left_on="id", right_on="flat",
                                                              suffixes=("_typed", ""))
    change = ine2011.learn(seen.chance.to_numpy(), (seen.found == "empty").to_numpy())
    print(f"door checks: {len(seen)} named flats, {(seen.found == 'empty').sum()} empty, "
          f"{seen.chance.sum():.1f} expected, so chances are multiplied by {change:.2f}")
    return change


def exact_flats(df: pd.DataFrame) -> pd.DataFrame:
    """Named flats with nobody registered, in buildings with no known reason for it."""
    named = exact.flats(DATA / "certificates.csv")
    table = exact.reliability(named, df)
    table.round(3).to_csv(OUT / "zaragoza_exact_flats.csv", index=False)
    print(table.round(2).to_string(index=False))
    right = dict(zip(table.unregistered.astype(str), table.share_right))

    f = exact.nobody_registered(named, df)
    f = f[(f.doubt == "") & f.clues.isna() & ~f.neighbours_say.isin(["whole", "squat"])
          & (f.share_unregistered >= exact.LOW) & (f.flat_m2 >= 30)].copy()
    group = pd.cut(f.share_unregistered, [0, .3, .4, .6, 1.01], right=False, labels=["20-30%", "30-40%", "40-60%", "60%+"])
    f["chance_right"] = group.astype(str).map(right)
    f["chance_2024"] = f.chance_right * f.chance_empty
    f["chance"] = ine2011.chance_today(f.chance_2024, (pd.Timestamp.today() - REGISTER).days / 365.25)
    f["family_size"] = f.flat_m2 >= 65
    f["maybe_taken"] = f.date >= "2025-01-01"  # on the market after the register was read
    f["score"] = f.chance * np.where(f.maybe_taken, 0.5, 1)
    # Family-size flats get walks; small ones go to the investor list, best first (walk 0).
    stops = f[f.family_size].groupby("id").agg(lat=("lat", "first"), lon=("lon", "first"), score=("score", "sum"))
    stops["walk"] = walks(stops, reach=1200)
    order = pd.concat([walking_order(g) for _, g in stops.groupby("walk")])
    big = f.id.where(f.family_size)
    f["walk"] = big.map(stops.walk).fillna(0).astype(int)
    f["stop"] = big.map(dict(zip(order.index, range(len(order))))).fillna(len(order))
    return f.sort_values(["stop", "score"], ascending=[True, False])


def main():
    df, certificates = blocks(), market.flat_certificates(DATA / "certificates.csv")
    today = certificates.date.max()
    past = today - pd.DateOffset(months=MONTHS)
    table = backtest(df, market.came_to_market(df, certificates, past, today),
                     market.train(df, certificates, past, MONTHS).predict(market.features(df, certificates, past)))
    table.to_csv(OUT / "zaragoza_family_backtest.csv", index=False)
    print(table.to_string(index=False))

    table = by_period(df, certificates)
    table.to_csv(OUT / "zaragoza_family_periods.csv", index=False)
    print(table.to_string(index=False))

    df["chance"] = market.train(df, certificates, today, MONTHS).predict(market.features(df, certificates, today))
    df["sells"] = df.chance / np.average(df.chance, weights=df.homes)
    evidence = pd.read_csv(DATA / "evidence.csv", index_col="id")
    city = zgz.load(DATA)
    city = city[city.is_normal_home].join(evidence, on="id").join(complaints.reports(DATA), on="id")
    city["chance_empty"] = ine2011.chance_empty(city)
    named = exact_flats(city)
    change = visits(named)
    named["chance"] = (named.chance * change).clip(upper=0.95)
    df["chance_empty"] = (df.id.map(city.set_index("id").chance_empty) * change).clip(upper=0.95)
    df["likely_empty"] = df.homes_unregistered * df.chance_empty
    df = df.join(evidence, on="id").join(complaints.reports(DATA), on="id")
    run_down = df.clues.notna() | df.neighbours_say.isin(["whole", "squat"])

    # Flats sold, let or advertised since 2024: somebody has probably just moved in, or an agent has it.
    recent = certificates[certificates.date >= "2024-01-01"].sort_values("date").drop_duplicates("flat", keep="last")
    df["doors_to_skip"] = df.id.map(recent.groupby("id").door.agg(lambda s: "; ".join(sorted(s.dropna())))).fillna("")
    top = (df.floors - df.top_floor_with_residents) >= 4  # 1-2 is normal even in full blocks
    tall_and_old = (df.year_built < 1970) & (df.floors >= 7)  # top floor empty 1.5 times more than chance
    df["check_first"] = np.select([top, tall_and_old], ["top floors", "upper floors"], "")

    ok = (df.doubt == "") & ~run_down & df.address.notna()
    family = df[ok & is_family(df)]
    family = family[family.chance >= family.chance.quantile(0.7)].copy()
    family["score"] = family.chance * family.likely_empty  # flats that are empty and in a block that sells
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

    place = ["walk", "address", "stair", "floor_text", "door", "flat_m2", "year_built", "family_size", "reason",
             "chance_right", "chance", "date", "maybe_taken", "homes", "homes_unregistered", "flat", "lat", "lon"]
    named[place].round({"chance_right": 2, "chance": 2, "lat": 5, "lon": 5}).to_csv(DATA / "leads_exact.csv", index=False)
    shown = ["address", "homes", "homes_unregistered", "area_m2", "year_built", "sells", "likely_empty", "check_first", "top_floor_with_residents", "doors_to_skip"]
    family[["walk", *shown, "id", "lat", "lon"]].round(5).to_csv(DATA / "leads_family.csv", index=False)
    investor[["why", *shown, "note", "id", "lat", "lon"]].round(5).to_csv(DATA / "leads_investor.csv", index=False)

    def rows(d, kind):
        return [{"id": r.id, "kind": kind, "walk": int(getattr(r, "walk", 0) or 0), "address": " / ".join(r.address.title().split(" / ")[:2]),
                 "homes": int(r.homes), "blank": int(r.homes_unregistered), "m2": round(r.area_m2), "year": int(r.year_built),
                 "sells": None if pd.isna(r.sells) else round(r.sells, 1), "top": r.check_first if isinstance(r.check_first, str) else "",
                 "likely": None if pd.isna(getattr(r, "likely_empty", None)) else round(r.likely_empty, 1),
                 "last": None if pd.isna(r.top_floor_with_residents) else int(r.top_floor_with_residents),
                 "skip": r.doors_to_skip if isinstance(r.doors_to_skip, str) else "", "why": getattr(r, "why", ""),
                 "note": n if isinstance(n := getattr(r, "note", ""), str) else ""} for r in d.itertuples()]
    doors = [{"id": r.flat, "kind": "exact" if r.family_size else "investor", "why": "" if r.family_size else "small flat, nobody registered", "walk": int(r.walk), "address": " / ".join(r.address.title().split(" / ")[:2]),
              "stair": r.stair if isinstance(r.stair, str) else "", "floor": str(r.floor_text), "door": r.door if isinstance(r.door, str) else "",
              "homes": int(r.homes), "blank": int(r.homes_unregistered), "m2": round(r.flat_m2), "year": int(r.year_built),
              "family": bool(r.family_size), "right": round(r.chance_right * 100), "chance": round(r.chance * 100), "none": r.share_unregistered >= 0.9999,
              "last": None if pd.isna(r.top_floor_with_residents) else int(r.top_floor_with_residents),
              "date": f"{r.date:%B %Y}", "taken": bool(r.maybe_taken)} for r in named.itertuples()]
    data = json.dumps(doors + rows(family, "family") + rows(investor, "investor"), ensure_ascii=False).replace("<", "\\u003c")
    (DATA / "field_app.html").write_text(TEMPLATE.read_text().replace("/*LEADS*/[]", data))
    print(f"exact: {len(named)} flats in {named.id.nunique()} buildings, {named.family_size.sum()} of 65+ m2, {named.walk.max()} walks")
    print(f"family: {len(family)} blocks, {int(family.homes_unregistered.sum()):,} unregistered flats, {family.walk.max()} walks, "
          f"{family.likely_empty.sum():.0f} likely empty, {(family.check_first != '').sum()} where the upper floors come first")
    size = named[named.family_size]
    print(f"chance empty, named family flats: today mean {size.chance.mean():.0%}, best 50 {size.chance.nlargest(50).mean():.0%} "
          f"(in 2024: {size.chance_2024.mean():.0%} and {size.chance_2024.nlargest(50).mean():.0%}), "
          f"an average flat in the city {ine2011.EMPTY_2020 / city.homes.sum():.0%}")
    print(investor.why.value_counts().to_string())


if __name__ == "__main__":
    main()
