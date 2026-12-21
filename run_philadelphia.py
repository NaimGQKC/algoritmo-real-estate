"""How well can public records find empty homes? Measured on Philadelphia."""
import pathlib

import numpy as np
import pandas as pd

from emptyhomes import core
from emptyhomes.adapters import philadelphia as phl

DATA = pathlib.Path("data/philadelphia")
OUT = pathlib.Path("results")

# What each level of data access would give us.
SPAIN_NO_PHOTOS = ["year_built", "area_m2", "stories", "area_vacancy_rate", "permits_recent"]
SPAIN_WITH_PHOTOS = SPAIN_NO_PHOTOS + ["condition_bad"]
US_RECORDS = SPAIN_WITH_PHOTOS + ["violations_recent", "years_since_sale", "mail_elsewhere", "homestead"]


def by_neighbourhood(df, score, k=50):
    """The agent's real use: the top k homes inside one postcode."""
    rows = []
    for zip_code, idx in df.groupby("zip").indices.items():
        y = df.label.to_numpy()[idx]
        if len(idx) < 2000 or y.sum() < 10:
            continue
        rows.append({"zip": zip_code, "base_rate": y.mean(),
                     f"precision@{k}": y[core.top_k(score[idx], k)].mean()})
    return pd.DataFrame(rows)


def main():
    phl.download(DATA)
    everyone = phl.load(DATA)
    # Only homes with no earlier vacancy record: finding ones nobody has flagged yet.
    df = everyone[everyone.prior == 0].reset_index(drop=True)
    print(f"{len(everyone):,} homes, {len(df):,} with no earlier record, "
          f"{int(df.label.sum()):,} of those found empty from 2024 on")

    scores = {
        "random": np.random.default_rng(0).random(len(df)),
        "rules, no photos": core.rule_score(df.drop(columns="condition_bad")),
        "rules + photos*": core.rule_score(df),
        "model: Spain data, no photos": core.cross_val_scores(df, SPAIN_NO_PHOTOS, df.tract.fillna("unknown")),
        "model: Spain data + photos*": core.cross_val_scores(df, SPAIN_WITH_PHOTOS, df.tract.fillna("unknown")),
        "model: US public records*": core.cross_val_scores(df, US_RECORDS, df.tract.fillna("unknown")),
    }
    table = pd.DataFrame({n: core.evaluate(df.label, s) for n, s in scores.items()}).T
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "philadelphia_citywide.csv")
    print("\nCitywide\n", table.drop(columns="homes").round(3).to_string())

    hoods = {}
    for name, s in scores.items():
        h = by_neighbourhood(df, s)
        low = h[h.base_rate < h.base_rate.median()]
        hoods[name] = {
            "areas": len(h),
            "precision@50 (median area)": h["precision@50"].median(),
            "lift@50 (median area)": (h["precision@50"] / h.base_rate).median(),
            "precision@50 (low-vacancy areas)": low["precision@50"].mean(),
            "base_rate (low-vacancy areas)": low.base_rate.mean(),
        }
    hoods = pd.DataFrame(hoods).T
    hoods.to_csv(OUT / "philadelphia_by_neighbourhood.csv")
    print("\nTop 50 inside one postcode\n", hoods.round(3).to_string())


if __name__ == "__main__":
    main()
