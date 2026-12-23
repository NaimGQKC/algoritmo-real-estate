"""Syracuse (US) open data: the only place found that publishes water on/off and empty homes, house by house.

Empty = the city's code inspectors list the building as vacant. Owner names and addresses are not downloaded.
"""
import pathlib
import re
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
# Public records that behave a little like a water meter: somebody living there leaves traces. Used with the 2024 file.
TRACES = {
    "address": ("QPD_2024_04_05_L1_ODP", {"id": "SBL", "address": "FullAddres"}, "FID"),
    "violation": ("Code_Violations_V2", {"id": "SBL", "kind": "complaint_type_name", "text": "violation", "date": "open_date"}, "ObjectId"),
    "request": ("SYRCityline_Requests_2021_Present", {"address": "Address", "kind": "Category", "date": "Created_at_local"}, "ObjectId"),
    "permit": ("Permit_Requests", {"address": "Full_Address", "date": "Issue_Date"}, "ObjectId"),
    "rental": ("Syracuse_Rental_Registry", {"id": "SBL", "date": "completion_date"}, "ObjectId"),
    "roll": ("Assessment_Final_Roll_2024_", {"id": "SBL"} | {f"discount{i}": f"Exemption_{i}_Description" for i in range(1, 7)}, "ObjectId"),
}
SHORT = {"STREET": "ST", "AVENUE": "AVE", "AV": "AVE", "ROAD": "RD", "DRIVE": "DR", "PLACE": "PL", "TERRACE": "TER", "TERR": "TER",
         "BOULEVARD": "BLVD", "LANE": "LN", "COURT": "CT", "NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W"}
HOMES = {"Single Family": 1, "Two Family": 2, "Three Family": 3, "1 Family Res": 1, "2 Family Res": 2, "3 Family Res": 3}


def _ask(service, **params):
    r = requests.post(SITE.format(service), data={"f": "json", "where": "1=1", "returnGeometry": "false", **params}, timeout=90)
    r.raise_for_status()
    answer = r.json()
    if "error" in answer:
        raise RuntimeError(f"{service}: {answer['error']}")
    return answer


def _fetch(service, names, order, path):
    if path.exists():
        return
    n = _ask(service, returnCountOnly="true")["count"]
    page = lambda at: _ask(service, outFields=",".join(names.values()), orderByFields=order,
                           resultOffset=at, resultRecordCount=1000)["features"]
    with ThreadPoolExecutor(4) as pool:
        rows = [x["attributes"] for part in pool.map(page, range(0, n, 1000)) for x in part]
    if len(rows) != n:
        raise RuntimeError(f"{service}: got {len(rows)} of {n} rows")
    pd.DataFrame(rows).rename(columns={v: k for k, v in names.items()}).to_csv(path, index=False)


def download(folder: pathlib.Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for year, (service, names) in FILES.items():
        _fetch(service, names, "SBL", folder / f"{year}.csv")
    for name, (service, names, order) in TRACES.items():
        _fetch(service, names, order, folder / f"trace_{name}.csv")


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


def same_address(text) -> str:
    """'435 Ellis Street Syracuse, New York' and '435 ELLIS ST' give the same key."""
    words = re.sub(r"[^A-Z0-9 -]", " ", re.sub(r"(SYRACUSE|,).*", "", str(text).upper())).split()
    return f"{words[0].split('-')[0]} {' '.join(sorted(SHORT.get(w, w) for w in words[1:]))}" if words else ""


def add_traces(d: pd.DataFrame, folder: pathlib.Path, until="2024-04-01") -> pd.DataFrame:
    """Signs that somebody lives there, or that nobody looks after the place, all dated before `until`."""
    t = {k: pd.read_csv(folder / f"trace_{k}.csv", low_memory=False) for k in TRACES}
    until, old = pd.Timestamp(until), lambda years: pd.Timestamp(until) - pd.DateOffset(years=years)
    for k in ("violation", "permit", "rental"):
        t[k]["date"] = pd.to_datetime(t[k].date, unit="ms", errors="coerce")
    t["request"]["date"] = pd.to_datetime(t["request"].date, format="%m/%d/%Y - %I:%M%p", errors="coerce")
    recent = {k: t[k][(t[k].date < until) & (t[k].date > old(y))] for k, y in {"violation": 4, "permit": 5, "rental": 4, "request": 10}.items()}
    address = d.id.map(t["address"].drop_duplicates("id").set_index("id").address).map(same_address)
    count = lambda keys, found: keys.map(found.value_counts()).fillna(0)

    v = recent["violation"].fillna({"kind": "", "text": ""})
    v = v[~(v.kind.str.contains("Vacant") | v.text.str.contains("acant|Unfit|occupied"))]  # those would give the answer away
    r = recent["request"].fillna({"kind": ""})
    r = r[~r.kind.str.contains("acant")]
    rubbish = r.kind.str.contains("Bulk|Large|Trash|Recycl|Garbage|Skipped|Cart")
    discounts = t["roll"].filter(like="discount").fillna("").agg(" ".join, axis=1)
    return d.assign(
        live_in_discount=d.id.isin(t["roll"].id[discounts.str.contains("STAR|AGED|VET|SENIOR")]).astype(int),
        complaints_inside=count(d.id, v[v.kind == "Property Maintenance-Int"].id),
        complaints_outside=count(d.id, v[v.kind.str.contains("Ext|Overgrowth|Trash")].id),
        rubbish_requests=count(address, r[rubbish].address.map(same_address)),
        other_requests=count(address, r[~rubbish].address.map(same_address)),
        permits=count(address, recent["permit"].address.map(same_address)),
        rental_check=d.id.isin(recent["rental"].id).astype(int))
