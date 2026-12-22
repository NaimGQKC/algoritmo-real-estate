"""Homes later approved for demolition or full renovation, or declared a ruin.

Source: minutes of Zaragoza's planning council, published on the city notice board. Many are
scans, so this needs pdftotext, pdftoppm and tesseract with Spanish (tesseract-ocr-spa).
Only addresses are extracted. Names of people in the minutes are never stored in the output.
"""
import os
import pathlib
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from .zaragoza import _plain, street_key

BOARD = "https://www.zaragoza.es/sede/servicio/tablon-edicto"
DECISIONS = ("Conceder|Declarar|Requerir|Incoar|Aprobar|Desestimar|Estimar|Resolver|Dar cuenta|Quedar enterad|"
             "Archivar|Ordenar|Imponer|Iniciar|Denegar|Autorizar|Inadmitir|Informar|Tener por|Rectificar|"
             "Aceptar|Admitir|Finalizar|Remitir")
SPLIT = re.compile(rf"(?=\b(?:{DECISIONS})\b)|(?<=[\s.)])(?=\d{{1,3}}\s?[.,]\s?-?\s?[A-Z])")
# Refusals, fines, works by a residents' community (people keep living there), and non-homes.
SKIP = re.compile(
    r"comunidad de propietarios| c p |eficiencia|accesibilidad|barreras|\bnaves?\b|industrial|telefon|hotel|"
    r"^\W*(\d+ )?(denegar|inadmitir|desestimar|incoar|imponer|finalizar|requerir|estimar|iniciar|rectificar|archivar)|"
    r"demolicion (parcial|interior)|valla|piscina en parcela|gestion de residuos|gasolinera|limpieza del solar|"
    r"marquesina|auxiliares|cubiertos")
KINDS = [
    ("demolition", r"(licencia( urbanistica)?|obras|para)( de| para)?( la| proceder a la)? (demolicion|derribo)"
                   r"( de| del)?( la| las| un| dos| una)? ?(edificacion|edificio|vivienda|inmueble|casa)"),
    ("building rebuild", r"rehabilitacion( integral| y ampliacion| y reforma| total)?( de| del)?( un)? edificio "
                         r"(para|de|de dos|de tres) ?(\w+ )?(viviendas?|\d)|"
                         r"rehabilitacion integral( de)?( un| el)? (edificio|inmueble)"),
    ("house renovation", r"rehabilitacion( integral| y ampliacion)?( de)? vivienda unifamiliar"),
]


# What the council says about a building, strongest first. Used to explain a lead, see evidence().
CLUES = [
    ("ruin", r"(declarar|declara|situacion|estado).{0,40}\bruina\b|ruina (inminente|economica)"),
    ("licence lapsed", r"caducidad de la licencia (urbanistica|de demolicion|de derribo)"),
    ("developer project", r"licencia( \w+){0,3} (demolicion|derribo)|rehabilitacion( integral| y ampliacion)?( de| del)?"
                          r"( un)? edificio|rehabilitacion integral|propuesta de intervencion|uso hotelero|para hotel"),
    ("ordered to seal or clear it", r"(cierre|cegado|cerrar|cerramiento|tapiado|vallado).{0,60}(acceso|huecos|envolvente|entrada)|"
                                    r"escombros|desinfec|desechos|insalubr|abandonad|deshabitad|desocupad|en desuso"),
    ("city did the works or fined the owner", r"ejecucion subsidiaria|multa coercitiva.{0,160}(reiterad|incumplim)"),
]
NOT_THE_BUILDING = re.compile(r"comunidad de propietarios|\bc p\b|\bsolar\b|\bbar\b|restaurante|denominad|valla publicitaria|"
                              r"accesibilidad|eficiencia|ascensor|unifamiliares|oficinas|local (dcho|izdo|dpdo)")


def clue(text: str) -> str:
    if NOT_THE_BUILDING.search(text[:400]):
        return ""
    return next((name for name, pattern in CLUES if re.search(pattern, text[:400])), "")


def classify(text: str) -> str:
    head = text[:300]
    if re.search(r"declarar (el estado|la situacion).{0,20}ruina", head):
        return "ruin"
    if SKIP.search(head) or not re.search(r"conceder|prorroga|quedar enterado|aceptar|aprobar", head[:140]):
        return ""
    return next((kind for kind, pattern in KINDS if re.search(pattern, head)), "")


def _to_text(pdf: bytes) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "a.pdf"
        path.write_bytes(pdf)
        text = subprocess.run(["pdftotext", "-layout", path, "-"], capture_output=True, text=True).stdout
        if len(text.split()) > 50:
            return text
        subprocess.run(["pdftoppm", "-r", "170", "-gray", path, f"{tmp}/p"], check=True)
        env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
        return "\n".join(subprocess.run(["tesseract", p, "-", "-l", "spa", "--psm", "6"], check=True, env=env,
                                        capture_output=True, text=True).stdout
                         for p in sorted(pathlib.Path(tmp).glob("p*.pgm")))


def download(folder: pathlib.Path, since: str) -> dict:
    """Save each meeting as text. Returns publication date per file. Slow the first time (scans)."""
    out = folder / "minutes"
    out.mkdir(parents=True, exist_ok=True)
    notices = []
    for start in range(0, 5000, 500):
        page = requests.get(BOARD, params={"rows": 500, "start": start},
                            headers={"Accept": "application/json"}, timeout=120).json()["result"]
        notices += page
        if len(page) < 500:
            break
    dates = {n["id"]: n["publicationDate"][:10] for n in notices
             if "Consejo de Gerencia" in n["tipo"]["title"] and n["publicationDate"] >= since}

    def save(doc):
        if not (out / f"{doc}.txt").exists():
            r = requests.get(f"{BOARD}/{doc}/document.pdf", timeout=120)
            r.raise_for_status()
            (out / f"{doc}.txt").write_text(_to_text(r.content))

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(save, dates))
    return dates


def _decisions(folder: pathlib.Path, dates: dict):
    """Yield (publication date, address, building ids, text) for each decision about a known address."""
    doors = pd.read_csv(folder / "doors.csv", dtype=str)
    streets = pd.read_csv(folder / "streets.csv", dtype=str).drop_duplicates("codigo")
    doors = doors.merge(streets[["codigo", "nombre_publico"]], left_on="codigo_via", right_on="codigo")
    known: dict = {}
    for name, number, ref in zip(doors.nombre_publico, doors.numero_policia, doors.referencia_catastral):
        m, key = re.match(r"\d+", str(number)), street_key(name)
        if m and len(key) >= 4 and isinstance(ref, str):
            known.setdefault(key, {}).setdefault(int(m[0]), set()).add(ref[:14])
    any_street = re.compile("|".join(rf"\b{re.escape(k)}" for k in sorted(known, key=len, reverse=True)))
    # Scans turn "nº 7" into "n.0 7" or "n.O 7", so allow a stray o/0/c before the number.
    number = re.compile(r"(?: n [o0c] ?[o0c]?(?= \d)| n| no| num| numero| nos)? ?(\d{1,3})\b"
                        r"(?! de (?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|sept|oct|nov|dic))")
    for doc in sorted(dates, key=int):
        text = re.sub(r"-\s*\n\s*", "", (folder / "minutes" / f"{doc}.txt").read_text(errors="ignore"))
        for item in map(_plain, SPLIT.split(re.sub(r"\s+", " ", text))):
            for street in any_street.finditer(item):
                n = number.match(item[street.end():street.end() + 18])
                if n and int(n[1]) in known[street[0]]:
                    yield dates[doc], f"{street[0]} {n[1]}", sorted(known[street[0]][int(n[1])]), item
                    break


def outcomes(folder: pathlib.Path, dates: dict) -> pd.DataFrame:
    """One row per address with a decision that suggests nobody was living there."""
    rows = [{"address": address, "kind": classify(text), "published": date, "ids": "|".join(ids)}
            for date, address, ids, text in _decisions(folder, dates) if classify(text)]
    found = pd.DataFrame(rows).drop_duplicates("address")
    excluded = folder / "planning_excluded.txt"  # hand-checked: not homes, or address unclear
    if excluded.exists():
        found = found[~found.address.isin(excluded.read_text().splitlines())]
    return found.reset_index(drop=True)


def evidence(folder: pathlib.Path, dates: dict) -> pd.DataFrame:
    """Per building: every kind of clue found, and the latest one with its date."""
    rows = [{"id": i, "clue": clue(text), "published": date}
            for date, _, ids, text in _decisions(folder, dates) if clue(text) for i in ids]
    d = pd.DataFrame(rows, columns=["id", "clue", "published"]).sort_values("published")
    return d.groupby("id").agg(clues=("clue", lambda s: "; ".join(sorted(set(s)))), last_clue=("clue", "last"),
                               last_clue_date=("published", "last"))
