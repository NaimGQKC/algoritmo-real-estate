"""Syracuse (US) open data: the only place found that publishes water on/off and empty homes, house by house.

Empty = the city's code inspectors list the building as vacant. Owner names and addresses are not downloaded.
"""
import pathlib
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

SITE = "https://services6.arcgis.com/bdPqSfflsdgFRVVM/arcgis/rest/services/{}/FeatureServer/0/query"
# our name: name in the file
OLD = {"id": "SBL", "kind": "LandUse", "empty": "VacantBuil", "water": "WaterServi", "water_debt": "OverdueWat",
       "year_built": "YearBuilt", "value": "AssessedVa", "owner_lives_there": "STAR"}
NEW = {"id": "SBL", "kind": "LU_parcel", "empty": "IPSVacant", "water": "WTR_ACTIVE", "year_built": "yr_built", "value": "total_av"}
FILES = {
    2017: ("parcel_data_august_2017", OLD | {"tax_debt": "TotTaxOwed", "area": "Nhood"}),
    2019: ("October_2019_Parcel", OLD | {"tax_debt": "Amount_Del", "area": "Neighborho"}),
    2024: ("QPD_2024_04_05_L1_ODP", NEW | {"area": "NHOOD"}),
    2026: ("QPD_2026_10_19_L1_ODP_view", NEW | {"area": "NHOOD"}),
}
HOMES = {"Single Family": 1, "Two Family": 2, "Three Family": 3, "1 Family Res": 1, "2 Family Res": 2, "3 Family Res": 3}


def _ask(service, **params):
    r = requests.post(SITE.format(service), data={"f": "json", "where": "1=1", "returnGeometry": "false", **params}, timeout=90)
    r.raise_for_status()
    answer = r.json()
    if "error" in answer:
        raise RuntimeError(f"{service}: {answer['error']}")
    return answer


def download(folder: pathlib.Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for year, (service, names) in FILES.items():
        path = folder / f"{year}.csv"
        if path.exists():
            continue
        n = _ask(service, returnCountOnly="true")["count"]
        page = lambda at: _ask(service, outFields=",".join(names.values()), orderByFields="SBL",
                               resultOffset=at, resultRecordCount=1000)["features"]
        with ThreadPoolExecutor(4) as pool:
            rows = [x["attributes"] for part in pool.map(page, range(0, n, 1000)) for x in part]
        if len(rows) != n:
            raise RuntimeError(f"{service}: got {len(rows)} of {n} rows")
        pd.DataFrame(rows).rename(columns={v: k for k, v in names.items()}).to_csv(path, index=False)


def load(folder: pathlib.Path, year: int) -> pd.DataFrame:
    """Houses of 1 to 3 homes."""
    d = pd.read_csv(folder / f"{year}.csv", dtype=str).drop_duplicates("id")
    d["homes"] = d.kind.map(HOMES)
    d = d[d.homes.notna()].reset_index(drop=True)
    text = lambda c: d[c].fillna("").str.strip()
    number = lambda c: pd.to_numeric(d[c].str.replace(r"[,$]", "", regex=True), errors="coerce")
    d["empty"] = (~text("empty").isin(["", "N"])).astype(int)
    d["water_off"] = (text("water") == "I").astype(int)
    d["water_on"] = (text("water") == "A").astype(int)
    d["year_built"] = number("year_built").where(lambda y: y > 1700)
    d["value"] = number("value")
    d["better_half"] = d.value >= d.groupby("homes").value.transform("median")
    for c in ("tax_debt", "water_debt"):
        if c in d:
            d[c] = number(c).fillna(0)
    if "owner_lives_there" in d:
        d["owner_lives_there"] = (text("owner_lives_there") == "Y").astype(int)
    d["area"] = d.area.fillna("unknown")
    group = d.groupby("area")["empty"]
    d["empty_nearby"] = (group.transform("sum") - d["empty"]) / (group.transform("size") - 1).clip(lower=1)
    return d
