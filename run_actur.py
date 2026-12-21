"""Ranked list of Actur buildings, plus a blind sheet to check it on foot."""
import pathlib

import numpy as np
import pandas as pd

from emptyhomes import core
from emptyhomes.adapters import zaragoza as zgz

DATA = pathlib.Path("data/zaragoza")
BOUNDARY = pathlib.Path("reference/actur_boundary.json")
N_CHECK = 60  # buildings per arm


def main():
    zgz.download(DATA)
    df = zgz.load(DATA, BOUNDARY)
    df["score"] = core.rule_score(df).round(3)
    df = df.sort_values(["score", "homes_certified"], ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    df.to_csv(DATA / "actur_ranked.csv", index=False)

    # Half from the top of the list, half at random from the rest, shuffled so the
    # person checking cannot tell which is which.
    top = df.head(N_CHECK).assign(arm="top")
    rest = df.iloc[N_CHECK:].sample(N_CHECK, random_state=0).assign(arm="random")
    sheet = pd.concat([top, rest]).sample(frac=1, random_state=1).reset_index(drop=True)
    sheet.insert(0, "check_id", sheet.index + 1)
    sheet[["check_id", "arm", "id"]].to_csv(DATA / "check_key.csv", index=False)
    blank = sheet[["check_id", "address", "homes_certified"]].copy()
    blank["homes_checked"] = ""
    blank["homes_empty"] = ""
    blank.to_csv(DATA / "field_check_sheet.csv", index=False)

    print(f"{len(df):,} buildings, {int(df.homes_certified.sum()):,} certified homes")
    print(df[["year_built", "area_m2", "homes_certified", "score"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
