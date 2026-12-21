"""Zaragoza, one row per building, from the city's open map service.

Key source: "Edificios 2024: viviendas y padrón municipal", which gives, per building, the
number of homes and the share with nobody on the residents register (padrón).
Built by the city and the University of Zaragoza. Dataset page:
https://www.zaragoza.es/web/espacio-de-datos/servicio/catalogo/3720
"""
import json
import pathlib

import numpy as np
import pandas as pd
import requests
from matplotlib.path import Path as Polygon
from scipy.spatial import cKDTree

API = "https://idezar-sig.zaragoza.es/servicios/geoserver/ogc/features/v1/collections"
CERTIFICATES = ("https://opendata.aragon.es/GA_OD_Core/download?resource_id=237"
                "&filters={%22prov%22:%22ZARAGOZA%22}&formato=csv")
LAYERS = {"buildings": ("ctsvg:viviendas_empadronadas_vista", "reference"),
          "doors": ("urbanismo:Portales", "canu"),
          "streets": ("urbanismo:Vias", "codigo")}
NOT_HOMES = "INDUST|EDUC|CULTO|AGRAR|RESIDENCIA|SANIT|DEPORT|TITULARIDAD|TURÍ|EMPRESA|INFRAEST"
M_PER_DEG = (83160, 111070)  # metres per degree of longitude, latitude at Zaragoza


def _layer(name: str, sort: str) -> pd.DataFrame:
    rows, start, size = [], 0, 5000
    while True:
        r = requests.get(f"{API}/{name}/items", timeout=120, params={
            "f": "application/geo+json", "limit": size, "startIndex": start, "sortby": sort})
        r.raise_for_status()
        page = r.json()["features"]
        for f in page:
            row = dict(f["properties"])
            if f["geometry"] and f["geometry"]["type"] == "MultiPolygon":
                ring = np.array(f["geometry"]["coordinates"][0][0])[:, :2]
                row["lon"], row["lat"] = ring.mean(axis=0)
            rows.append(row)
        start += size
        if len(page) < size:
            return pd.DataFrame(rows)


def download(folder: pathlib.Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, (layer, sort) in LAYERS.items():
        if not (folder / f"{name}.csv").exists():
            _layer(layer, sort).to_csv(folder / f"{name}.csv", index=False)
    path = folder / "certificates.csv"
    if not path.exists():
        r = requests.get(CERTIFICATES, timeout=900)
        r.raise_for_status()
        path.write_bytes(r.content)


def load(folder: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(folder / "buildings.csv").rename(columns={
        "reference": "id", "ano_cons": "year_built", "ano_ref": "year_reformed",
        "cat_nplantas": "floors", "pob_maxnplanta": "top_floor_with_residents",
        "n_viviendas_est": "homes", "sup_mediaviv": "area_m2", "categoria_equip": "category"})
    df = df[df.homes > 0].copy()
    # A few buildings have more registered homes than counted homes, giving negative shares.
    df["share_unregistered"] = df.z_vi2024_nopadron.clip(0, 100) / 100
    df["homes_unregistered"] = (df.share_unregistered * df.homes).round()

    xy = np.c_[df.lon, df.lat] * M_PER_DEG
    near = cKDTree(xy).query_ball_point(xy, 150)
    homes, year = df.homes.to_numpy(), df.year_built.to_numpy()
    df["homes_nearby"] = [homes[i].sum() for i in near]
    df["age_nearby"] = [np.median(year[i]) for i in near]

    # Sheds, warehouses, schools and scattered weekend plots are not useful leads.
    df["is_normal_home"] = (~df.category.fillna("").str.contains(NOT_HOMES)
                            & df.area_m2.between(35, 300) & (df.homes_nearby >= 100))

    doors = pd.read_csv(folder / "doors.csv", dtype=str)
    streets = pd.read_csv(folder / "streets.csv", dtype=str).drop_duplicates("codigo")
    doors = doors.merge(streets[["codigo", "nombre_publico"]], left_on="codigo_via", right_on="codigo", how="left")
    doors["address"] = doors.nombre_publico.fillna("?") + " " + doors.numero_policia.fillna("")
    df["address"] = df.id.map(doors.groupby("referencia_catastral").address.agg(
        lambda s: " / ".join(sorted(set(s))[:3])))

    # A recent energy certificate usually means the home was just sold or let.
    cert = pd.read_csv(folder / "certificates.csv", low_memory=False)
    recent = cert[pd.to_datetime(cert.fec_emision, errors="coerce") >= "2024-01-01"]
    df["certificates_since_2024"] = (
        df.id.map(recent.refcatastral.fillna("").str[:14].value_counts()).fillna(0).astype(int))
    return df.reset_index(drop=True)


def inside(df: pd.DataFrame, boundary: pathlib.Path) -> np.ndarray:
    ring = json.loads(boundary.read_text())["geojson"]["coordinates"][0]
    return Polygon(ring).contains_points(df[["lon", "lat"]])
