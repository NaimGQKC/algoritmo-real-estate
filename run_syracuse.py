"""What would better data buy us? Measured in Syracuse (US), where water on/off and empty homes are both public."""
import pathlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from emptyhomes import core
from emptyhomes.adapters import syracuse

DATA = pathlib.Path("data/syracuse")
FREE = ["year_built", "value", "homes", "empty_nearby"]
OWNER, DEBT, WATER = ["owner_lives_there"], ["tax_debt", "water_debt"], ["water_off", "water_on"]
STEPS = {"free facts": FREE, "+ owner lives there": FREE + OWNER, "+ unpaid tax and water bills": FREE + OWNER + DEBT,
         "+ water on/off": FREE + OWNER + DEBT + WATER}
# 2024 has no owner or debt columns, but other public records can stand in for them.
LIVES = FREE + ["live_in_discount"]
TRACES = ["complaints_inside", "rubbish_requests", "other_requests", "permits", "rental_check"]
STEPS_2024 = {"free facts": FREE, "+ live-in tax discount": LIVES, "+ signs of life": LIVES + TRACES,
              "+ complaints about the outside": LIVES + TRACES + ["complaints_outside"],
              "+ water on/off": LIVES + TRACES + ["complaints_outside"] + WATER}
JOBS = [(y, s) for y in (2017, 2019) for s in STEPS] + [(2024, s) for s in STEPS_2024]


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
    """Hit rate in the top 100 of the better half by value. Areas are held out whole, split 8 different ways.

    One split of one model moved these numbers a lot, so two kinds of model are averaged over the splits.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    year, name = job
    d = syracuse.load(DATA, year)
    if year == 2024:
        d = syracuse.add_traces(d, DATA)
    d = d[d.better_half].reset_index(drop=True)
    x, y = d[(STEPS_2024 if year == 2024 else STEPS)[name]].astype(float), d["empty"].to_numpy()
    for c in x.columns.difference(["year_built", "homes", "empty_nearby"]):
        x[c] = np.log1p(x[c].clip(lower=0))
    x, top = x.fillna(x.median()), {"simple": [], "trees": []}
    for seed in range(8):
        models = {"simple": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
                  "trees": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=80, min_samples_leaf=20,
                                                          l2_regularization=5, random_state=seed)}
        for kind, model in models.items():
            score = np.zeros(len(d))
            for a, b in GroupKFold(5, shuffle=True, random_state=seed).split(x, y, d.area):
                score[b] = model.fit(x.iloc[a], y[a]).predict_proba(x.iloc[b])[:, 1]
            top[kind].append(y[core.top_k(score, 100)].mean())
    s, t = top["simple"], top["trees"]
    return {"year": year, "data": name, "average": y.mean(), "top100": np.mean(s), "worst": min(s), "best": max(s),
            "top100_trees": np.mean(t), "worst_trees": min(t), "best_trees": max(t)}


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
    with ProcessPoolExecutor(4) as pool:
        steps = pd.DataFrame(pool.map(step, JOBS))
        learning = pd.DataFrame(pool.map(visits, [(y, s, n) for y in (2017, 2019) for s in (ends[1], ends[-1]) for n in (100, 300, 1000)]))
    for name, t in {"signs": signs(), "later": later(), "steps": steps, "visits": learning}.items():
        t.round(4).to_csv(f"results/syracuse_{name}.csv", index=False)
        print(f"\n{name}\n{t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
