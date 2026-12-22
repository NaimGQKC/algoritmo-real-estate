"""Residents' complaints to Zaragoza city council that say a home or building is empty.

Open data: https://www.zaragoza.es/sede/servicio/quejas-sugerencias.json
Complaints are written by private people, so only those about buildings are kept, with
phone numbers, emails and ID numbers removed. They stay in data/, never in git.
"""
import datetime as dt
import json
import pathlib
import re
import time

import pandas as pd
import requests

from .zaragoza import _plain, street_key

URL = "https://www.zaragoza.es/sede/servicio/quejas-sugerencias.json"
HOME = r"(edificio|vivienda|casa|inmueble|finca|bloque|piso|portal|chalet|propiedad)s?"
EMPTY = r"(abandon|deshabitad|desocupad|vac[ií][oa]|ruina|ruinos|okupad|tapiad|semiderru|sin habitar|en desuso)"
SAYS_EMPTY = re.compile(rf"\b{HOME}\b.{{0,60}}\b{EMPTY}|\b{EMPTY}\w*\b.{{0,40}}\b{HOME}\b|"
                        r"no (vive|habita|reside) nadie|nadie (vive|habita|reside)|\bokupas?\b", re.I)
PRIVATE = re.compile(r"[\w.+-]+@[\w-]+\.\w+|(?:\+?34[ .-]?)?\b[6789]\d{2}(?:[ .-]?\d{2,3}){2,3}\b|\b\d{7,8}[ -]?[A-Za-z]\b")


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", PRIVATE.sub("[x]", text))


def _window(start: dt.date, end: dt.date) -> list:
    """All complaints between two dates. The service returns 500 at most, so split if full."""
    for attempt in range(4):
        try:
            r = requests.get(URL, params={"rows": 500, "start_date": f"{start}T00:00:00Z", "end_date": f"{end}T00:00:00Z"},
                             headers={"Accept": "application/json"}, timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(3)
    found = r.json()
    found = found if isinstance(found, list) else found.get("result") or []
    if len(found) >= 500 and (end - start).days > 1:
        middle = start + (end - start) // 2
        return _window(start, middle) + _window(middle, end)
    return found


def download(folder: pathlib.Path, since: str = "2013-01-01") -> None:
    """Save complaints that say somewhere is empty (about 15 minutes for all years)."""
    end, first, kept = dt.date.today(), dt.date.fromisoformat(since), {}
    while end > first:
        start = max(first, end - dt.timedelta(10))
        for c in _window(start, end):
            text = clean(f"{c.get('title') or ''} || {c.get('description') or ''}")
            if SAYS_EMPTY.search(text):
                kept[c["service_request_id"]] = {"date": c["requested_datetime"][:10], "text": text[:1500],
                                                 "address": c.get("address_string") or ""}
        end = start
    (folder / "complaints.json").write_text(json.dumps(kept, ensure_ascii=False))


def buildings(folder: pathlib.Path) -> dict:
    """(street, number) -> building ids."""
    doors = pd.read_csv(folder / "doors.csv", dtype=str)
    streets = pd.read_csv(folder / "streets.csv", dtype=str).drop_duplicates("codigo")
    doors = doors.merge(streets[["codigo", "nombre_publico"]], left_on="codigo_via", right_on="codigo")
    known: dict = {}
    for name, number, ref in zip(doors.nombre_publico, doors.numero_policia, doors.referencia_catastral):
        m = re.match(r"\d+", str(number))
        if m and isinstance(ref, str):
            known.setdefault((street_key(name), int(m[0])), set()).add(ref[:14])
    return known


def candidates(folder: pathlib.Path) -> pd.DataFrame:
    """Complaints that name a known address, for a person to read.

    About 1 in 3 is really about an empty home. Write those to neighbour_reports.csv with the
    columns kind (whole, flat, squat), date, address, BEFORE looking at the register.
    """
    known = buildings(folder)
    streets = re.compile("|".join(rf"\b{re.escape(s)}\b" for s in sorted({s for s, _ in known if len(s) >= 4}, key=len, reverse=True)))
    number = re.compile(r"(?: n o| no| n| num| numero| nos| portal)? ?(\d{1,3})\b")
    rows = []
    for c in json.loads((folder / "complaints.json").read_text()).values():
        text = _plain(c["address"] + " | " + c["text"])
        named = {(m[0], int(n[1])) for m in streets.finditer(text) if (n := number.match(text[m.end():m.end() + 14]))}
        rows += [{"date": c["date"], "address": f"{s} {n}", "text": c["text"]} for s, n in named if (s, n) in known]
    return pd.DataFrame(rows, columns=["date", "address", "text"]).sort_values("date", ascending=False)


def reports(folder: pathlib.Path) -> pd.DataFrame:
    """Hand-read complaints, one row per building: kind and date of the latest."""
    path = folder / "neighbour_reports.csv"
    if not path.exists():
        return pd.DataFrame(columns=["neighbours_say", "neighbours_date"]).rename_axis("id")
    known, rows = buildings(folder), []
    for r in pd.read_csv(path, dtype=str).itertuples():
        street, number = r.address.rsplit(" ", 1)
        rows += [{"id": i, "neighbours_say": r.kind, "neighbours_date": r.date} for i in known.get((street, int(number)), ())]
    return pd.DataFrame(rows).sort_values("neighbours_date").drop_duplicates("id", keep="last").set_index("id")
