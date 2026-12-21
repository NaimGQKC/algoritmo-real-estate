"""Do homes that were later demolished, rebuilt or declared a ruin appear on our list?

These decisions are the only free, building-level evidence of real emptiness we found.
"""
import pathlib

import pandas as pd
from scipy.stats import beta

from emptyhomes.adapters import zaragoza as zgz
from emptyhomes.adapters import zaragoza_planning as planning

DATA = pathlib.Path("data/zaragoza")


def range_95(k, n):
    return (round(beta.ppf(0.025, k, n - k + 1), 4) if k else 0.0,
            round(beta.ppf(0.975, k + 1, n - k), 4) if k < n else 1.0)


def main():
    zgz.download(DATA)
    found = planning.outcomes(DATA, planning.download(DATA, since="2024-01"))
    kind = {i: r.kind for r in found.itertuples() for i in r.ids.split("|")}
    df = zgz.load(DATA)
    df = df[df.is_normal_home].copy()
    df["kind"] = df.id.map(kind).fillna("")
    df["hit"], df["nobody"] = df.kind != "", df.share_unregistered == 1
    df["group"] = (pd.cut(df.homes, [0, 1, 4, 9, 19, 9999]).astype(str)
                   + pd.cut(df.year_built, [0, 1920, 1940, 1950, 1960, 1970, 1980, 3000]).astype(str))
    similar = df[~df.hit].groupby("group").nobody.mean()

    rows = []
    gone = df.kind.isin(["demolition", "ruin"])
    for name, d in {"any decision": df[df.hit], "demolition or ruin": df[gone],
                    "demolition or ruin, one-home buildings": df[gone & (df.homes == 1)],
                    "full rebuild of a block": df[df.kind == "building rebuild"],
                    "renovation of a house": df[df.kind == "house renovation"]}.items():
        k = int(d.nobody.sum())
        rows.append({"decision": name, "buildings": len(d), "nobody_registered_before": k,
                     "share": k / len(d), "range_95": range_95(k, len(d)),
                     "similar_buildings": d.group.map(similar).mean()})
    a = pd.DataFrame(rows).round(3)

    rows = []
    for name, m in {"nobody registered": df.nobody, "40-99% unregistered": df.share_unregistered.between(0.4, 0.9999),
                    "under 40%": df.share_unregistered < 0.4, "all buildings": df.homes > 0}.items():
        k, n = int(df.hit[m].sum()), int(m.sum())
        rows.append({"buildings_with": name, "n": n, "got_a_decision": k, "share": k / n, "range_95": range_95(k, n)})
    b = pd.DataFrame(rows).round(4)
    print(a.to_string(index=False), b.to_string(index=False), sep="\n\n")
    a.to_csv("results/zaragoza_outcomes.csv", index=False)
    b.to_csv("results/zaragoza_outcome_rates.csv", index=False)


if __name__ == "__main__":
    main()
