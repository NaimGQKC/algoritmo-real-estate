"""Two groups of flats for the water company to compare: our named flats, and similar flats we did not name.

They return two totals, never a flat's status. The groups are called A and B; only the key says which is ours.
"""
import pathlib

import numpy as np
import pandas as pd

from emptyhomes import exact
from emptyhomes.adapters import zaragoza as zgz

DATA = pathlib.Path("data/zaragoza")


def similar(ours: pd.DataFrame, others: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """For each of our flats, one random other flat of the same size and building age group, never used twice."""
    group = lambda d: (pd.cut(d.flat_m2, [0, 50, 65, 80, 100, 1e5]).astype(str)
                       + pd.cut(d.year_built, [0, 1940, 1960, 1970, 1980, 3000]).astype(str))
    pool = {k: list(g.sample(frac=1, random_state=seed).flat) for k, g in others.groupby(group(others))}
    picked = [pool[k].pop() if pool.get(k) else None for k in group(ours)]
    return ours.assign(other=picked).dropna(subset="other")


def main():
    ours = pd.read_csv(DATA / "leads_exact.csv", dtype={"flat": str}).drop_duplicates("flat")
    certified = exact.flats(DATA / "certificates.csv")
    others = certified[~certified.flat.isin(ours.flat)].drop_duplicates("flat")
    others = others.merge(zgz.load(DATA).query("is_normal_home")[["id", "year_built"]], on="id")
    pairs = similar(ours, others)
    rng = np.random.default_rng()
    names = rng.permutation(["A", "B"])
    out = pd.concat([pd.DataFrame({"referencia_catastral": pairs.flat, "grupo": names[0]}),
                     pd.DataFrame({"referencia_catastral": pairs.other, "grupo": names[1]})]).sample(frac=1, random_state=1)
    out.to_csv(DATA / "blind_test.csv", index=False)
    (DATA / "blind_test_key.txt").write_text(f"Our flats are group {names[0]}\n")
    print(f"{len(pairs)} flats per group")


if __name__ == "__main__":
    main()
