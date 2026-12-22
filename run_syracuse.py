"""What would better data buy us? Measured in Syracuse (US), where water on/off and empty homes are both public."""
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from emptyhomes import core
from emptyhomes.adapters import syracuse

DATA = pathlib.Path("data/syracuse")
FREE = ["year_built", "value", "homes", "empty_nearby"]
STEPS = {"free facts": FREE, "+ owner lives there": FREE + ["owner_lives_there"],
         "+ unpaid tax and water bills": FREE + ["owner_lives_there", "tax_debt", "water_debt"],
         "+ water on/off": FREE + ["owner_lives_there", "tax_debt", "water_debt", "water_off", "water_on"]}


def signs() -> pd.DataFrame:
    rows = []
    for year in syracuse.FILES:
        d = syracuse.load(DATA, year)
        away = d.owner_lives_there == 0 if "owner_lives_there" in d else None
        groups = {"all": d.homes > 0, "water off": d.water_off == 1, "water on": d.water_on == 1,
                  "water off, better half by value": (d.water_off == 1) & d.better_half}
        if away is not None:
            groups |= {"owner elsewhere": away, "owner elsewhere, unpaid water bill": away & (d.water_debt > 0),
                       "owner elsewhere, unpaid tax": away & (d.tax_debt > 0), "owner elsewhere, water off": away & (d.water_off == 1)}
        rows += [{"year": year, "homes": k, "n": int(m.sum()), "empty": d["empty"][m].mean(),
                  "share_of_all_empty": d["empty"][m].sum() / d["empty"].sum()} for k, m in groups.items()]
    return pd.DataFrame(rows)


def later() -> pd.DataFrame:
    """Homes NOT yet listed as empty: how many get listed in a later file?"""
    rows, years = [], list(syracuse.FILES)
    for i, year in enumerate(years[:-1]):
        d = syracuse.load(DATA, year)
        d = d[d["empty"] == 0]
        after = pd.concat([syracuse.load(DATA, y).query("`empty` == 1").id for y in years[i + 1:]])
        for name, m in {"water off": d.water_off == 1, "water on": d.water_on == 1}.items():
            rows.append({"from": year, "homes": name, "n": int(m.sum()), "listed_later": d.id[m].isin(after).mean()})
    return pd.DataFrame(rows)


def step(job):
    """Hit rate in the top 100 of the better half by value. Areas are held out whole."""
    year, name = job
    d = syracuse.load(DATA, year)
    d = d[d.better_half].reset_index(drop=True).assign(label=lambda x: x["empty"])
    score = core.cross_val_scores(d, STEPS[name], d.area)
    return {"year": year, "data": name, "average": d.label.mean(),
            **{f"top{k}": d.label.to_numpy()[core.top_k(score, k)].mean() for k in (50, 100, 200)}}


def visits(job):
    """Learn only from `n` random door visits, then rank everything else."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    year, name, n = job
    d = syracuse.load(DATA, year)
    d = d[d.better_half].reset_index(drop=True)
    x, y, hits = d[STEPS[name]].fillna(d[STEPS[name]].median()), d["empty"].to_numpy(), []
    for seed in range(20):
        seen = np.random.default_rng(seed).choice(len(d), n, replace=False)
        if y[seen].min() == y[seen].max():
            hits.append(y.mean())
            continue
        score = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(x.iloc[seen], y[seen]).predict_proba(x)[:, 1]
        score[seen] = -1
        hits.append(y[core.top_k(score, 100)].mean())
    return {"year": year, "data": name, "visits": n, "top100": np.mean(hits), "worst": np.min(hits), "best": np.max(hits)}


def main():
    syracuse.download(DATA)
    ends = list(STEPS)
    with ProcessPoolExecutor(3) as pool:
        steps = pd.DataFrame(pool.map(step, [(y, s) for y in (2017, 2019) for s in STEPS]))
        learning = pd.DataFrame(pool.map(visits, [(y, s, n) for y in (2017, 2019) for s in (ends[1], ends[-1]) for n in (100, 300, 1000)]))
    for name, t in {"signs": signs(), "later": later(), "steps": steps, "visits": learning}.items():
        t.round(4).to_csv(f"results/syracuse_{name}.csv", index=False)
        print(f"\n{name}\n{t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
