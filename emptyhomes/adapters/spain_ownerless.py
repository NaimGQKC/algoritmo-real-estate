"""Properties in Spain with no known owner, from the state gazette (BOE).

When nobody seems to own a property, the state opens an "expediente de investigación" and
must publish it. This covers the whole country, often down to a single flat. If no owner
shows up, the state becomes the owner and usually sells at public auction.

Uses the official BOE data feed and the public notice pages, and obeys robots.txt: the XML
export and any notice BOE has blocked are not fetched. No names of people are stored.
"""
import datetime as dt
import json
import pathlib
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

SITE = "https://www.boe.es"
CITY_REFERENCE = re.compile(r"\b\d{7}[A-Z]{2}\d{4}[A-Z]\d{4}[A-Z]{2}\b")  # cadastral reference of an urban property
RURAL = re.compile(r"r[uú]stic|pol[ií]gono|paraje", re.I)


def _get(path: str, **kwargs):
    for _ in range(4):
        try:
            r = requests.get(SITE + path, timeout=40, **kwargs)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            time.sleep(3)
    return None


def allowed(path: str, robots: str) -> bool:
    """True if robots.txt lets us open this path. The longest matching rule wins."""
    best = (-1, True)
    for kind, rule in re.findall(r"^(Allow|Disallow):\s*(\S+)", robots, re.M | re.I):
        if re.match(re.escape(rule).replace(r"\*", ".*").replace(r"\$", "$"), path):
            best = max(best, (len(rule), kind.lower() == "allow"))
    return best[1]


def is_investigation(title: str) -> bool:
    return bool(re.search(r"investigaci[oó]n", title, re.I) and re.search(r"Hacienda|Patrimonio del Estado", title, re.I))


def notice_text(page: str) -> str:
    """The notice itself, without the page footer (which has BOE's own address)."""
    text = page.partition('id="textoxslt">')[2].partition('class="linkSubir"')[0]
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>?", " ", text)).strip()


def _titles(node):
    if isinstance(node, dict):
        if "titulo" in node and "identificador" in node:
            yield node["identificador"], node["titulo"]
        for value in node.values():
            yield from _titles(value)
    elif isinstance(node, list):
        for value in node:
            yield from _titles(value)


def facts(title: str, body: str) -> dict:
    """Only facts about the property, never about people."""
    size = re.search(r"(\d[\d.,]*) ?(?:m2|m²|metros cuadrados)", body)
    place = re.search(r"(?:t[ée]rmino municipal|municipio|localidad) de ([A-ZÁÉÍÓÚÑ][\wáéíóúñüç'’ -]+?)(?:[,.(;]|$)", title + ". " + body)
    street = re.search(r"\b((?:calle|c/|avenida|avda\.?|plaza|r[uú]a|traves[ií]a|barrio|paseo|camino|carretera) ?[^.;()]{3,60}?"
                       r"\d{1,3}\b)", title + ". " + body, re.I)
    kind = next((name for name, words in (("flat", r"\b(piso|vivienda|escalera|planta|Pl: ?\d|Es: ?\w)"),
                                          ("plot", r"\bsolar\b|sin edificar|\bsuelo\b"),
                                          ("house or building", r"\bcasa\b|edificio|construid|edificad"))
                 if re.search(words, title + body, re.I)), "unknown")
    return {"municipality": place[1].strip() if place else "", "street": street[1].strip() if street else "",
            "kind": kind, "m2": size[1].rstrip(".,") if size else "",
            "reference": " ".join(sorted(set(CITY_REFERENCE.findall(body)))[:4])}


def notices(day: dt.date) -> list:
    r = _get(f"/datosabiertos/api/boe/sumario/{day:%Y%m%d}", headers={"Accept": "application/json"})
    return [(day, i, t) for i, t in _titles(r.json()) if i.startswith("BOE-B") and is_investigation(t)] if r else []


def read(notice: tuple, robots: str) -> dict | None:
    day, number, title = notice
    path = f"/diario_boe/txt.php?id={number}"
    r = _get(path) if allowed(path, robots) else None
    if r is None:
        return None
    body = notice_text(r.text)
    time.sleep(0.3)
    return {"published": day, "notice": number, **facts(title, body), "rural": bool(RURAL.search(title)),
            "url": SITE + path}


def download(folder: pathlib.Path, since: str = "2018-01-01") -> pd.DataFrame:
    """Write ownerless.csv (about half an hour for all years; far less for a few months)."""
    first = dt.date.fromisoformat(since)
    days = [first + dt.timedelta(n) for n in range((dt.date.today() - first).days + 1)]
    with ThreadPoolExecutor(3) as pool:
        return save(folder, [n for batch in pool.map(notices, days) for n in batch])


def save(folder: pathlib.Path, found: list) -> pd.DataFrame:
    robots = requests.get(f"{SITE}/robots.txt", timeout=40).text
    with ThreadPoolExecutor(3) as pool:
        rows = [r for r in pool.map(lambda n: read(n, robots), found) if r]
    table = pd.DataFrame(rows).sort_values("published", ascending=False)
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "ownerless.csv", index=False)
    return table


def leads(table: pd.DataFrame) -> pd.DataFrame:
    """Built properties in towns: an urban reference, and not a plot or farmland."""
    return table[(table.reference.fillna("") != "") & ~table.rural & (table.kind != "plot")]
