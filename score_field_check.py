"""Turn the filled-in field sheet into precision, lift and their uncertainty."""
import pathlib

import numpy as np
import pandas as pd

DATA = pathlib.Path("data/zaragoza")


def summarise(sheet: pd.DataFrame, key: pd.DataFrame, draws: int = 10_000, seed: int = 0) -> dict:
    """Share of checked homes that are empty in each arm, resampling whole buildings."""
    m = sheet.merge(key, on="check_id")
    for c in ("homes_checked", "homes_empty"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m = m[m.homes_checked > 0].fillna({"homes_empty": 0})
    if (m.homes_empty > m.homes_checked).any():
        raise ValueError("a building has more empty homes than homes checked")
    rng = np.random.default_rng(seed)
    out, boot = {}, {}
    if not (m.arm == "random").any():
        raise ValueError("no checked buildings in the 'random' group")
    for arm, a in m.groupby("arm"):
        e, n = a.homes_empty.to_numpy(), a.homes_checked.to_numpy()
        pick = rng.integers(0, len(a), (draws, len(a)))
        boot[arm] = e[pick].sum(1) / n[pick].sum(1)
        out[f"{arm}_share_empty"] = e.sum() / n.sum()
        out[f"{arm}_range_95"] = tuple(np.percentile(boot[arm], [2.5, 97.5]).round(3))
        out[f"{arm}_homes_checked"] = int(n.sum())
    for arm in boot.keys() - {"random"}:
        out[f"{arm}_gap"] = out[f"{arm}_share_empty"] - out["random_share_empty"]
        out[f"{arm}_gap_range_95"] = tuple(np.percentile(boot[arm] - boot["random"], [2.5, 97.5]).round(3))
    return out


if __name__ == "__main__":
    for k, v in summarise(pd.read_csv(DATA / "field_check_sheet.csv"),
                          pd.read_csv(DATA / "check_key.csv")).items():
        print(f"{k}: {v}")
