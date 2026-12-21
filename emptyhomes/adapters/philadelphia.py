"""Philadelphia open data: the test bed, because it publishes which homes are empty.

Label = a vacancy violation or vacant-property licence dated 2024 or later.
Features only use events dated before 2024, except where marked SNAPSHOT.
No owner names or mailing addresses are downloaded.
"""
import pathlib

import numpy as np
import pandas as pd
import requests

API = "https://phl.carto.com/api/v2/sql"
CUTOFF = "2024-01-01"

QUERIES = {
    "homes": """select parcel_number as id, year_built, total_livable_area as area,
        number_stories as stories, exterior_condition as ext_cond,
        coalesce(homestead_exemption,0) as homestead, census_tract as tract, zip_code as zip,
        case when mailing_street is not null and upper(trim(mailing_street)) <> upper(trim(location))
             then 1 else 0 end as mail_elsewhere
        from opa_properties_public where category_code='1'""",
    "violations": f"""select opa_account_num as id,
        count(*) filter (where violationdate>='2019-01-01' and violationdate<'{CUTOFF}'
                         and violationcodetitle not ilike '%vacant%') as viol_pre,
        count(*) filter (where violationcodetitle ilike '%vacant%' and violationdate<'{CUTOFF}') as vac_prior,
        count(*) filter (where violationcodetitle ilike '%vacant%' and violationdate>='{CUTOFF}') as vac_after
        from violations where opa_account_num is not null group by 1""",
    "licences": f"""select opa_account_num as id,
        count(*) filter (where initialissuedate<'{CUTOFF}') as lic_prior,
        count(*) filter (where initialissuedate>='{CUTOFF}' or licensestatus='Active') as lic_after
        from business_licenses
        where licensetype ilike 'Vacant Residential%' and opa_account_num is not null group by 1""",
    "permits": f"""select opa_account_num as id, count(*) as permits_pre from permits
        where permitissuedate>='2019-01-01' and permitissuedate<'{CUTOFF}'
        and opa_account_num is not null group by 1""",
    "deeds": f"""select opa_account_num as id, max(document_date) as deed_pre from rtt_summary
        where document_type ilike 'DEED%' and document_date<'{CUTOFF}'
        and opa_account_num is not null group by 1""",
}


def download(folder: pathlib.Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, query in QUERIES.items():
        path = folder / f"{name}.csv"
        if path.exists():
            continue
        r = requests.get(API, params={"q": query, "format": "csv"}, timeout=900)
        r.raise_for_status()
        path.write_bytes(r.content)


def load(folder: pathlib.Path) -> pd.DataFrame:
    read = lambda n: pd.read_csv(folder / f"{n}.csv", dtype={"id": str, "zip": str, "tract": str},
                                 low_memory=False)
    df = read("homes").drop_duplicates("id")
    for name in ("violations", "licences", "permits", "deeds"):
        df = df.merge(read(name).drop_duplicates("id"), on="id", how="left")
    counts = ["viol_pre", "vac_prior", "vac_after", "lic_prior", "lic_after", "permits_pre"]
    df[counts] = df[counts].fillna(0)

    df["prior"] = ((df.vac_prior + df.lic_prior) > 0).astype(int)
    df["label"] = ((df.vac_after + df.lic_after) > 0).astype(int)
    year = pd.to_numeric(df.year_built, errors="coerce")
    df["year_built"] = year.where(year.between(1700, 2023))
    area = pd.to_numeric(df.area, errors="coerce")
    df["area_m2"] = area.where(area > 0) * 0.0929
    df["stories"] = pd.to_numeric(df.stories, errors="coerce")
    cond = pd.to_numeric(df.ext_cond, errors="coerce")
    # 1 = new ... 4 = average ... 7 = sealed/structurally compromised. SNAPSHOT.
    df["condition_bad"] = ((cond.where(cond.between(1, 7)) - 4) / 3).clip(lower=0)
    deed = pd.to_datetime(df.deed_pre, utc=True, errors="coerce")
    df["years_since_sale"] = (pd.Timestamp(CUTOFF, tz="UTC") - deed).dt.days / 365.25
    df["permits_recent"] = df.permits_pre
    df["violations_recent"] = df.viol_pre

    # Share of *other* homes in the census tract with vacancy evidence before the cutoff.
    g = df.groupby("tract").prior
    df["area_vacancy_rate"] = (g.transform("sum") - df.prior) / (g.transform("size") - 1).replace(0, np.nan)
    return df
