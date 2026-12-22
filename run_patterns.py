"""Which patterns point to an empty home? Tests each one on data it was not learned from."""
import pathlib

import numpy as np
import pandas as pd
from scipy.special import gammaln
from sklearn.metrics import roc_auc_score

from emptyhomes import exact, signals
from emptyhomes.adapters import ine2011, ine2021, zaragoza as zgz, zaragoza_complaints as complaints

DATA, OUT = pathlib.Path("data/zaragoza"), pathlib.Path("results")
RAW = pathlib.Path("data/ine2011/Microdatos_viviendas.txt")
RAW_2021 = pathlib.Path("data/ine2021/CensoViviendas_2021.tab")
GROUND = ["00", "0", "BJ", "PB", "SM", "BC"]


def spread(values) -> str:
    return "%.2f to %.2f" % tuple(np.percentile(values, [2.5, 97.5]))


def top_floor(d: pd.DataFrame, flats: pd.DataFrame, mistakes: float = 0.014, draws: int = 500) -> list[dict]:
    """Is the whole top floor without residents more often than chance, given the building's total?"""
    b = d[d.share_unregistered.between(0.1, 0.9)].copy()
    b["top"] = np.fmax(b.id.map(flats.groupby("id").floor.max()), b.top_floor_with_residents)
    b = b[b.top_floor_with_residents.notna() & b.id.isin(flats.id) & (b.top >= 1)]
    b["each"] = (b.homes / b.top).round().clip(lower=1)
    b = b[(b.each <= 3) & (b.homes_unregistered > 0) & (b.homes_unregistered < b.homes)]
    choose = lambda n, k: np.where(k < 0, -np.inf, gammaln(n + 1) - gammaln(np.maximum(k, 0) + 1) - gammaln(np.maximum(n - k, 0) + 1))
    b["chance"] = np.exp(choose(b.homes - b.each, b.homes_unregistered - b.each) - choose(b.homes, b.homes_unregistered))
    b["seen"] = b.top_floor_with_residents < b.top
    rng, rows, old = np.random.default_rng(1), [], b.year_built < 1970
    for name, x in {"built before 1970, 6+ floors": b[old & (b.top >= 6)], "built before 1970, 4-5 floors": b[old & b.top.between(4, 5)],
                    "built before 1970, up to 3 floors": b[old & (b.top <= 3)], "built since 1970, 6+ floors": b[~old & (b.top >= 6)],
                    "built since 1970, up to 5 floors": b[~old & (b.top <= 5)]}.items():
        seen, chance = x.seen.to_numpy(), x.chance.to_numpy()
        ratio = lambda i: (seen[i].sum() - mistakes * len(i)) / chance[i].sum()
        rows.append({"pattern": "top floor without residents, against chance", "group": name, "buildings": len(x), "result": round(ratio(np.arange(len(x))), 2),
                     "range_95": spread([ratio(rng.integers(0, len(x), len(x))) for _ in range(draws)])})
    return rows


def ground_floor(d: pd.DataFrame, flats: pd.DataFrame, draws: int = 300) -> list[dict]:
    """Extra unregistered homes in buildings with a ground-floor home, against similar buildings without."""
    b = d[d.lodging == 0].copy()
    b["certified"] = b.id.map(flats.groupby("id").size())
    b["ground"] = b.id.isin(flats.id[flats.floor_text.isin(GROUND)]) * 1.0
    b = b[b.certified >= 3]
    kind = pd.DataFrame({"y": pd.cut(b.year_built, [0, *[i - 1 for i in ine2011.DECADES], 2021], labels=False),
                         "f": pd.cut(b.floors, [0, 3, 4, 5, 6, 8, 99], labels=False), "h": pd.cut(b.homes, [0, 6, 9, 14, 20, 40, 9999], labels=False),
                         "m": pd.cut(b.area_m2, [0, 60, 80, 301], labels=False)})
    ok = kind.notna().all(axis=1) & b.homes_unregistered.notna()
    b, code = b[ok], kind[ok].astype(int) @ [1000, 100, 10, 1]
    code = pd.factorize(code)[0]
    v = np.c_[b.homes_unregistered, b.ground, b.block_unregistered_2013.fillna(0.13) * b.homes, b.certified, b.homes].astype(float)

    def extra(i):
        s, x = code[i], v[i]
        n = np.bincount(s, minlength=code.max() + 1)[s]
        r = np.column_stack([c - np.bincount(s, c, minlength=code.max() + 1)[s] / n for c in x.T]) / np.sqrt(x[:, [4]])
        return np.linalg.lstsq(r[:, 1:], r[:, 0], rcond=1e-10)[0][0]
    rng, rows, old = np.random.default_rng(0), [], (b.year_built < 1970).to_numpy()
    for name, keep in {"all": old | True, "built before 1970": old, "built since 1970": ~old}.items():
        i = np.flatnonzero(keep)
        rows.append({"pattern": "extra unregistered homes where there is a ground-floor home", "group": name, "buildings": len(i),
                     "result": round(extra(i), 2), "range_95": spread([extra(rng.choice(i, len(i))) for _ in range(draws)])})
    return rows


def census(d: pd.DataFrame) -> list[dict]:
    """Does the 2011 census pattern hold in the city's own later data, which it never saw?"""
    d = d.assign(empty=ine2011.empty_like_2011(d)).dropna(subset=["share_unregistered"])
    mean = lambda g, c: np.average(g[c], weights=g.homes)
    b = pd.DataFrame([{"empty": mean(g, "empty"), "share": mean(g, "share_unregistered"), "homes": g.homes.sum()}
                      for name, g in d.groupby("block") if name])
    b = b[b.homes >= 30]
    evidence = pd.read_csv(DATA / "evidence.csv", index_col="id")
    reported = d.id.isin(evidence.index[evidence.clues.notna()]) | d.id.isin(complaints.reports(DATA).index)
    rng, y, p = np.random.default_rng(0), reported.to_numpy(), d["empty"].to_numpy()
    picks = [rng.integers(0, len(b), len(b)) for _ in range(300)]
    corr = lambda x: x["empty"].corr(x.share, method="spearman")
    draws = [rng.integers(0, len(y), len(y)) for _ in range(200)]
    return [{"pattern": "census pattern against unregistered share per street block (correlation)", "group": "all", "buildings": len(b),
             "result": round(corr(b), 2), "range_95": spread([corr(b.iloc[i]) for i in picks])},
            {"pattern": "census pattern finds buildings with reports of neglect (AUC, 0.5 is guessing)", "group": f"{y.sum()} reported",
             "buildings": len(y), "result": round(roc_auc_score(y, p), 2), "range_95": spread([roc_auc_score(y[i], p[i]) for i in draws])}]


def size_of_flat(d: pd.DataFrame, flats: pd.DataFrame, homes: pd.DataFrame, draws: int = 200) -> list[dict]:
    """The 2021 census says small flats are more often nobody's main home. Does that pick the right building? The right door?"""
    known = d[d.share_unregistered.notna()]
    rng, y, w = np.random.default_rng(0), known.share_unregistered.to_numpy(), known.homes.to_numpy()
    p21 = ine2021.not_main(homes, known.area_m2, known.year_built, known.floors - 1)
    corr = lambda i, p: np.cov(p[i], y[i], aweights=w[i])[0, 1] / np.sqrt(np.cov(p[i], aweights=w[i]) * np.cov(y[i], aweights=w[i]))
    everyone, picks = np.arange(len(y)), [rng.integers(0, len(y), len(y)) for _ in range(draws)]
    rows = [{"pattern": f"{name} census pattern against unregistered share per building (correlation)", "group": "all", "buildings": len(y),
             "result": round(corr(everyone, p), 2), "range_95": spread([corr(i, p) for i in picks])}
            for name, p in {"2011": ine2011.empty_like_2011(known), "2021": p21}.items()]

    # Certified flats on the top floor: some are known to have nobody registered. Is it the ones the census expects?
    f = flats.merge(known, on="id")
    f = f[f.flat_m2.between(20, 400) & (f.floor >= 2) & f.top_floor_with_residents.notna() & f.share_unregistered.between(0.1, 0.9)]
    f = f[(f.floor == f.groupby("id").floor.transform("max")) & (f.floor >= f.floors - 2)]
    odds = lambda p: np.log(p / (1 - p))
    size = odds(ine2021.not_main(homes, f.flat_m2, f.year_built, f.floors - 1)) - odds(ine2021.not_main(homes, f.area_m2, f.year_built, f.floors - 1))
    each = np.log((f.homes / (f.floors - 1)).clip(1, 12))
    base = np.c_[np.ones(len(f)), odds(f.share_unregistered), each, odds(f.share_unregistered) * each, f.floors - 1 - f.floor, f.floors]
    hit = (f.floor > f.top_floor_with_residents).to_numpy() * 1.0
    one = np.ones(len(f))
    times, z = signals.strength(size, base, hit, one, 0 * one, pd.factorize(f.id)[0], counts=False)
    slope, error = np.log(times), abs(np.log(times) / z)
    return rows + [{"pattern": "2021 size pattern between flats of one building (1 = as in the census, 0 = no use)", "group": f"{len(f)} top-floor flats",
                    "buildings": f.id.nunique(), "result": round(slope, 2), "range_95": f"{slope - 1.96 * error:.2f} to {slope + 1.96 * error:.2f}"}]


def main():
    if RAW.exists():
        ine2011.summarise(RAW).to_csv(ine2011.TABLE, index=False)
    t = pd.read_csv(ine2011.TABLE)
    known = t[["lived_in", "second_home", "empty"]]
    print("2011, buildings of 4+ homes:", (known.sum() / known.to_numpy().sum()).round(3).to_dict())
    d = zgz.load(DATA)
    d = d[d.is_normal_home & (d.homes >= 4) & (d.year_built < zgz.NEW_SINCE)]
    flats = exact.flats(DATA / "certificates.csv")
    flats = flats[flats.id.isin(d.id)]
    rows = census(d) + top_floor(d, flats) + ground_floor(d, flats)
    if RAW_2021.exists():
        homes = ine2021.flats(RAW_2021)
        by_size = ine2021.table(homes)
        by_size.round(3).to_csv(OUT / "zaragoza_homes_2021.csv", index=False)
        print("2021, flats that are nobody's main home:\n", by_size.pivot(index="built", columns="m2", values="not_main").round(2).to_string())
        rows += size_of_flat(d, flats, homes)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "zaragoza_patterns.csv", index=False)
    print(table.to_string(index=False))

    d["chance"], d["like_2011"] = ine2011.chance_empty(d), ine2011.empty_like_2011(d)
    d["built"] = pd.cut(d.year_built, [0, 1940, 1950, 1960, 1970, 1980, 1990, 2000, 2020],
                        labels=["to 1940", "1940s", "1950s", "1960s", "1970s", "1980s", "1990s", "2000-20"])
    g = d.groupby("built", observed=True)
    kinds = pd.DataFrame({"homes": g.homes.sum(), "unregistered": g.homes_unregistered.sum() / g.homes.sum(),
                          "empty_in_2011": g.apply(lambda x: np.average(x.like_2011, weights=x.homes)),
                          "chance_empty_if_unregistered": g.apply(lambda x: (x.chance * x.homes_unregistered).sum() / x.homes_unregistered.sum())})
    kinds.round(3).to_csv(OUT / "zaragoza_chance_empty.csv")
    print(kinds.round(2).to_string())


if __name__ == "__main__":
    main()
