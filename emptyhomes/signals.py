"""Extra signals per building, and a strict test of whether each one tells us anything new.

Block figures for 2024 come from Zaragoza's open data (www.zaragoza.es/contenidos/datosabiertos/SOCIO24/ETRS89/).
None of them is used in the leads: run_signals.py shows that they do not improve the ranking.
"""
import json
import pathlib

import numpy as np
import pandas as pd
import requests
from matplotlib.path import Path
from pyproj import Transformer
from scipy.spatial import cKDTree

SOURCE = "https://www.zaragoza.es/contenidos/datosabiertos/SOCIO24/ETRS89/"
HOUSING, PEOPLE, AGES, ORIGIN = (f"MZN_{n}_24_anominazado.geojson" for n in
                                 ("SUPMEDIAVIV", "VIVIENDAS_NPERS", "GENERACIONES_CUALITATIVAS", "ORIGEN_NACIMIENTO"))
INCOME = "CUSEC_RENTA22_PERSONAHOGAR_24.geojson"
BLOCK = {HOUSING: {"no_lift": "Zps_noasc", "living_on_2nd_floor_or_higher": "Zps_2ptmas", "lived_in_home_m2": "supviv_noec",
                   "m2_per_person": "suppsviv_noec", "last_reform": "anorefo_noec", "crowded_homes": "Zpsmn12m2viv"},
         PEOPLE: {"one_person_homes": "ZV1P", "homes_all_over_80": "ZVIMS80", "single_parents": "ZVMNP", "two_households_in_a_home": "ZVI2MSHG"},
         AGES: {"oldest_generation": "Z_SILEN", "young_adults": "Z_Z"},
         ORIGIN: {"born_elsewhere_in_spain": "ZNAC_RESTESP", "born_abroad": "ZNAC_EXT"}}
METRES = [83_300, 111_300]


def download(folder: pathlib.Path):
    folder.mkdir(parents=True, exist_ok=True)
    for name in [*BLOCK, INCOME]:
        if not (folder / name).exists():
            answer = requests.get(SOURCE + name, timeout=60)
            answer.raise_for_status()
            (folder / name).write_bytes(answer.content)


def sections(df: pd.DataFrame, features: list) -> np.ndarray:
    """Which neighbourhood (census section) each building stands in, or -1."""
    to_degrees = Transformer.from_crs(25830, 4326, always_xy=True)
    xy, found = df[["lon", "lat"]].to_numpy(), np.full(len(df), -1)
    for i, f in enumerate(features):
        shape = f["geometry"]
        for part in [shape["coordinates"]] if shape["type"] == "Polygon" else shape["coordinates"]:
            ring = np.array(part[0])[:, :2]
            if abs(ring[0, 0]) > 400:  # metres, not degrees
                ring = np.c_[to_degrees.transform(ring[:, 0], ring[:, 1])]
            found[Path(ring).contains_points(xy)] = i
    return found


def build(df: pd.DataFrame, folder: pathlib.Path, blocks_csv: pathlib.Path, reported: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """One column per signal, one row per building; and the neighbourhood of each building."""
    x = pd.DataFrame(index=df.index)
    for name, columns in BLOCK.items():
        t = pd.DataFrame([f["properties"] for f in json.loads((folder / name).read_text())["features"]])
        t = t.set_index(t.COD_MAN.astype(str).str.zfill(8))
        t = t[~t.index.duplicated()]
        for new, old in columns.items():
            x[new] = df.block.map(pd.to_numeric(t[old], errors="coerce"))
    b = pd.read_csv(blocks_csv, dtype={"cod_man": str}).drop_duplicates(["cod_man", "year"]).set_index("cod_man")
    y13, y24, y25 = (b[b.year == y] for y in (2013, 2024, 2025))
    x["over_65_in_2013"], x["over_65_in_2024"] = df.block.map(y13.z65ym), df.block.map(y24.z65ym)
    x["over_85_in_2013"] = df.block.map(y13.ps85yms / y13.ps25)
    x["lost_lived_in_homes_2024_25"] = -(df.block.map(y25.vi / y24.vi) - 1).clip(-0.3, 0.3)
    x["more_unregistered_since_2013"] = df.block_unregistered_2024 - df.block_unregistered_2013

    features = json.loads((folder / INCOME).read_text())["features"]
    section = sections(df, features)
    income = pd.to_numeric(pd.Series([f["properties"]["RNM2022_PS"] for f in features]), errors="coerce")
    x["income_per_person"] = pd.Series(section, index=df.index).map(income)

    x["age"], x["storeys"], x["average_m2"] = 2024 - df.year_built, df.floors, df.area_m2
    x["homes_per_floor"] = df.homes / df.floors
    x["never_reformed"] = (df.year_reformed.fillna(0) <= df.year_built) * 1.0
    x["smaller_than_lived_in_homes"] = x.lived_in_home_m2 - df.area_m2

    xy = df[["lon", "lat"]].to_numpy() * METRES
    tree, homes, blank = cKDTree(xy), df.homes.to_numpy(), df.homes_unregistered.to_numpy()
    near, close = tree.query_ball_point(xy, 150), tree.query_ball_point(xy, 30)
    x["unregistered_nearby"] = [(blank[i].sum() - blank[j]) / max(homes[i].sum() - homes[j], 1) for j, i in enumerate(near)]
    x["homes_nearby"] = np.log([homes[i].sum() for i in near])
    x["tourist_lets_nearby"] = [df.lodging.to_numpy()[i].sum() for i in near]
    x["neglect_reports_30_150m"] = [reported[i].sum() - reported[c].sum() for i, c in zip(near, close)]
    away = lambda lon, lat: np.hypot(*((df[["lon", "lat"]].to_numpy() - [lon, lat]) * METRES).T) / 1000
    x["km_to_centre"] = away(-0.8773, 41.6563)
    x["km_to_campus"] = np.minimum(away(-0.8990, 41.6420), away(-0.8870, 41.6835))
    return x.replace([np.inf, -np.inf], np.nan).astype(float), section


def standard(x) -> np.ndarray:
    """Every signal on the same scale: 1 = one ordinary step up."""
    return ((x - x.mean()) / x.std()).clip(-4, 4).fillna(0).to_numpy()


def strength(signal, base, y, weight, offset, groups, counts: bool) -> tuple[float, float]:
    """How much one step up in the signal multiplies the odds (or the count), and its z score.

    `base` holds what we already know. The z score allows for neighbours being alike.
    """
    x, b = np.c_[base, signal], np.zeros(np.shape(base)[1] + 1)
    for _ in range(50):
        eta = np.clip(x @ b + offset, -15, 15)
        mean = np.exp(eta) if counts else 1 / (1 + np.exp(-eta))
        curve = weight * (mean if counts else mean * (1 - mean))
        hessian = (x * curve[:, None]).T @ x + 1e-6 * np.eye(len(b))
        step = np.linalg.solve(hessian, x.T @ (weight * (y - mean)))
        b += step
        if np.abs(step).max() < 1e-7:
            break
    score = np.zeros((groups.max() + 1, len(b)))
    np.add.at(score, groups, x * (weight * (y - mean))[:, None])
    inverse = np.linalg.inv(hessian)
    return float(np.exp(b[-1])), float(b[-1] / np.sqrt((inverse @ (score.T @ score) @ inverse)[-1, -1]))
