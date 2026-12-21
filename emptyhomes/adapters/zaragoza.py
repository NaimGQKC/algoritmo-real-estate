"""Zaragoza, one row per building, from the city's open map service.

Key source: "Edificios 2024: viviendas y padrón municipal", which gives, per building, the
number of homes and the share with nobody on the residents register (padrón).
Built by the city and the University of Zaragoza. Dataset page:
https://www.zaragoza.es/web/espacio-de-datos/servicio/catalogo/3720
"""
import json
import pathlib
import re
import unicodedata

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
          "streets": ("urbanismo:Vias", "codigo"),
          "blocks": ("ctsvg:mzn_sociobasic_anonimizadas", "ogc_fid")}
BLOCK_SHAPES = "ctsvg:mzn_isv_anoni"  # same census blocks, in longitude/latitude
LODGING = "https://www.zaragoza.es/sede/servicio/alojamiento"
NEW_SINCE = 2021  # newer buildings are often finished but not yet lived in
STREET_TYPES = (r"^(calle|cl|c|avenida|avda|avd|av|plaza|pza|pl|paseo|po|ps|p|camino|cno|cm|carretera|ctra|"
                r"ronda|travesia|via|glorieta|pasaje|pj|callejon|urbanizacion|barrio|calleja|parque|grupo|"
                r"senda|cuesta|costa|andador|particular)\s+")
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


def _lodging() -> pd.DataFrame:
    """Hotels and tourist lets listed by the city. Phone numbers are not kept."""
    rows, total = [], 1
    while len(rows) < total:
        r = requests.get(LODGING, params={"rows": 500, "start": len(rows)},
                         headers={"Accept": "application/json"}, timeout=120)
        r.raise_for_status()
        page = r.json()
        if not page["result"]:
            break
        total = page["totalCount"]
        rows += [{"address": x.get("streetAddress"), "kind": x.get("categoria")} for x in page["result"]]
    return pd.DataFrame(rows)


def _block_shapes() -> dict:
    r = requests.get(f"{API}/{BLOCK_SHAPES}/items", timeout=120, params={
        "f": "application/geo+json", "limit": 10000, "sortby": "cod_man"})
    r.raise_for_status()
    return {f["properties"]["cod_man"]: [[c[:2] for c in part[0]] for part in f["geometry"]["coordinates"]]
            for f in r.json()["features"] if f["geometry"]}


def _plain(text) -> str:
    text = unicodedata.normalize("NFD", str(text).lower())
    return re.sub(r"[^a-z0-9]+", " ", "".join(c for c in text if unicodedata.category(c) != "Mn")).strip()


def street_key(name) -> str:
    """'Calle de San Miguel' and 'C/ San Miguel' both become 'san miguel'."""
    name = re.sub(STREET_TYPES, "", _plain(name))
    return re.sub(r"^(de la|de los|de las|del|de|la|el|los|las) ", "", name)


def address_key(address) -> tuple[str, int] | None:
    """Street and first number of a written address, or None if it has no number."""
    m = re.match(r"(.*?)\s+(?:n |no |num )?(\d{1,3})\b", _plain(address))
    return (street_key(m[1]), int(m[2])) if m else None


def download(folder: pathlib.Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "lodging.csv").exists():
        _lodging().to_csv(folder / "lodging.csv", index=False)
    if not (folder / "block_shapes.json").exists():
        (folder / "block_shapes.json").write_text(json.dumps(_block_shapes()))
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
    df = df.reset_index(drop=True)
    _add_lodging(df, doors, pd.read_csv(folder / "lodging.csv"))
    _add_block_history(df, pd.read_csv(folder / "blocks.csv", dtype={"cod_man": str}),
                       json.loads((folder / "block_shapes.json").read_text()))
    whole_commercial = cert[cert.tipoedi == "Edificio completo"].refcatastral.fillna("").str[:14]

    # Why "nobody registered" may not mean "empty". An empty text means no known reason.
    reasons = {"new or just rebuilt": df[["year_built", "year_reformed"]].max(axis=1) >= NEW_SINCE,
               "no address, may be a matching error": df.address.isna(),
               "commercial building": df.id.isin(set(whole_commercial)),
               "hotel or tourist flats": df.lodging > 0,
               "sold or let since 2024": (df.certificates_since_2024 > 0) & (df.homes < 5)}
    df["doubt"] = ""
    for text, hit in reasons.items():
        df.loc[hit, "doubt"] = df.doubt[hit].where(df.doubt[hit] == "", df.doubt[hit] + "; ") + text
    return df


def _add_lodging(df: pd.DataFrame, doors: pd.DataFrame, lodging: pd.DataFrame) -> None:
    ids: dict = {}
    for name, number, ref in zip(doors.nombre_publico, doors.numero_policia, doors.referencia_catastral):
        m = re.match(r"\d+", str(number))
        if m and isinstance(ref, str):
            ids.setdefault((street_key(name), int(m[0])), set()).add(ref[:14])
    hits = [b for a in lodging.address.dropna() for b in ids.get(address_key(a), ())]
    df["lodging"] = df.id.map(pd.Series(hits).value_counts()).fillna(0).astype(int)


def _add_block_history(df: pd.DataFrame, blocks: pd.DataFrame, shapes: dict) -> None:
    """Share of homes with nobody registered in the surrounding street block, by year.

    'vi' counts homes with someone registered; for 2013 only households ('hg') are published.
    """
    points = df[["lon", "lat"]].to_numpy()
    tree, block = cKDTree(points), np.full(len(df), "", dtype=object)
    for code, parts in shapes.items():
        for part in map(np.array, parts):
            low, high = part.min(0), part.max(0)
            near = np.array(tree.query_ball_point((low + high) / 2, np.hypot(*(high - low)) / 2 + 1e-6), int)
            if len(near):
                block[near[Polygon(part).contains_points(points[near])]] = code
    df["block"] = block
    lived = blocks.assign(n=blocks.vi.fillna(blocks.hg)).pivot_table(index="cod_man", columns="year", values="n")
    here = df[df.block != ""].groupby("block").agg(homes=("homes", "sum"), nobody=("homes_unregistered", "sum"))
    lived = lived.reindex(here.index)
    # Use a block only if our buildings add up to the city's own 2024 count.
    good = (here.homes >= 10) & (lived[2024] / (here.homes - here.nobody)).between(0.9, 1.1)
    for year in (2013, 2024, 2025):
        df[f"block_unregistered_{year}"] = df.block.map((1 - lived[year] / here.homes).clip(0, 1)[good])


def inside(df: pd.DataFrame, boundary: pathlib.Path) -> np.ndarray:
    ring = json.loads(boundary.read_text())["geojson"]["coordinates"][0]
    return Polygon(ring).contains_points(df[["lon", "lat"]])
