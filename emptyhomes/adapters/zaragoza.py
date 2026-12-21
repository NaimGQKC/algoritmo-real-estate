"""Zaragoza, one row per building, from Aragón's open energy-certificate register.

Catastro (the property registry) refused connections from the machine this was built
on, so the certificate register stands in. It only covers homes sold or rented since
2013, so some buildings are missing. homes_certified is a floor on homes per building;
property_units is the highest unit number seen and also counts garages and storerooms.
Data: opendata.aragon.es, CC BY 4.0. Boundary: OpenStreetMap, ODbL.
"""
import json
import pathlib

import numpy as np
import pandas as pd
import requests
from matplotlib.path import Path as Polygon
from pyproj import Transformer

CERTIFICATES = ("https://opendata.aragon.es/GA_OD_Core/download?resource_id=237"
                "&filters={%22prov%22:%22ZARAGOZA%22}&formato=csv")


def download(folder: pathlib.Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "certificates.csv"
    if not path.exists():
        r = requests.get(CERTIFICATES, timeout=900)
        r.raise_for_status()
        path.write_bytes(r.content)


def _coords(text: pd.Series):
    """'678224,06 , 4614445,7' (UTM zone 30N) -> longitude, latitude."""
    xy = text.fillna("").str.split(" , ", expand=True)
    x, y = (pd.to_numeric(xy[i].str.replace(",", "."), errors="coerce") for i in (0, 1))
    return Transformer.from_crs(25830, 4326, always_xy=True).transform(x.to_numpy(), y.to_numpy())


def load(folder: pathlib.Path, boundary: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(folder / "certificates.csv", low_memory=False)
    df = df[(df.munic == "ZARAGOZA") & df.tipoedi.fillna("").str.contains("Vivienda")].copy()
    df["lon"], df["lat"] = _coords(df.coordenadas)

    shape = json.loads(boundary.read_text())["geojson"]
    ring = shape["coordinates"][0] if shape["type"] == "Polygon" else shape["coordinates"][0][0]
    inside = Polygon(ring).contains_points(np.c_[df.lon.fillna(0), df.lat.fillna(0)])
    df = df[inside]

    ref = df.refcatastral.fillna("").str.replace("/", "", regex=False)
    df = df.assign(
        building=ref.str[:14],
        unit=ref.str[14:18],
        unit_no=pd.to_numeric(ref.str[14:18], errors="coerce"),
        street=df.direccion.str.replace(r"\s+(Es|Pl|Pt|Bl|Portal|Esc)[:.].*$", "", regex=True).str.strip(),
        area=pd.to_numeric(df.superficie, errors="coerce"),
        year=pd.to_numeric(df.anio, errors="coerce"),
        issued=pd.to_datetime(df.fec_emision, errors="coerce"),
    )
    df = df[df.building.str.len() == 14]
    g = df.groupby("building")
    out = pd.DataFrame({
        "address": g.street.agg(lambda s: s.mode().iat[0] if len(s.mode()) else ""),
        "year_built": g.year.median(),
        "area_m2": g.area.median(),
        "homes_certified": g.unit.nunique(),
        "property_units": g.unit_no.max(),
        "certified_since_2024": g.issued.agg(lambda s: int((s >= "2024-01-01").sum())),
        "lat": g.lat.median(),
        "lon": g.lon.median(),
    }).reset_index()
    out = out.rename(columns={"building": "id"})
    out["year_built"] = out.year_built.where(out.year_built.between(1800, 2026))
    return out
