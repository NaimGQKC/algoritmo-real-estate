# Empty-home detection: can free data do it?

Research date: 21 December 2026.

**Words used here.** *Precision*: of the homes we flag, the share that really are empty.
*Base rate*: the share you would find empty by picking at random. *Lift*: precision
divided by base rate (3x = three times better than random).

## 1. Verdict

| Product | Verdict |
|---|---|
| Ranked list of likely-empty **flats in Actur**, free data | **No-go.** Nothing free and public says anything about one flat's occupancy, and the building-level clues do not separate one tidy 1980s-90s block from another. |
| Finding **visibly neglected houses** (old quarters, villages) from photos | **Maybe.** Worked in Philadelphia. Untested in Spain. |
| **Targeting buildings or areas** and letting owners identify themselves | **Go.** Needs no detection. |

Actur is close to the worst case: flats in managed blocks, little visible neglect, in a
city where only **4.7%** of homes are empty (Zaragoza province: 12.3%).

## 2. Precision: what I measured

Spain publishes no list of which homes are empty, so **precision in Actur cannot be
measured from public data.** I measured on Philadelphia, which does publish it (inspector
violations and vacant-property licences).

- 463,026 single-family homes; 413,871 had no vacancy record before 2024.
- Test: predict which of those were found empty from 2024 on (4,658, or **1.1%**).
- Models were always scored on areas they had not been trained on.

| Method (top 500 citywide) | Precision | Lift |
|---|---|---|
| Random | 1.0% | 1x |
| Hand-made rules, data Spain has, no photos | 1.6% | 1.4x |
| Trained model, data Spain has, no photos | 3.4% | 3x |
| Hand-made rules + building condition* | 19.4% | 17x |
| Trained model + building condition* | 17.6% (likely range 15-22%) | 16x |
| Trained model + US public records* | 21% | 19x |

Inside a single postcode (the agent's real situation), top 50, middle postcode:
**without photos the list is no better than random** (0.9x). With condition it is about
6x. In low-vacancy postcodes, with condition, precision was 3-4% against a 0.5% base rate.

\* **Read the starred rows as a best case.**
- "Condition" is the city assessor's rating, used as a stand-in for what a photo would
  show. It has no date, so it may have been updated after a home was found empty.
- It mostly catches run-down houses. **Among homes rated normal, "data Spain has + condition"
  drops to 2.4% (2.5x).** Actur is nearly all normal-looking.
- Two US record fields (owner-occupier tax relief, owner lives elsewhere) are today's
  values, not 2023's.

Other limits: the city only records vacancies it catches, so true precision is probably
higher but unknown. Philadelphia abandoned rowhouses are not Zaragoza empty flats. In
Spain there are no labelled examples, so only the hand-made rules are usable today.

### Accuracy target

- **Actur, free data:** do not promise one.
- **Gate before investing more:** check 60 top-ranked and 60 random buildings on foot (at
  least 500 homes per group). Continue only if the top group is at least **2x** the random
  group and the range on the gap excludes zero. I expect it to fail; it would also give
  the first real vacancy number for Actur.
- **Visibly neglected houses with photos:** 15-20% of the top list is a reasonable hope,
  not a measured Spanish figure.

## 3. Goal: top of list vs random

| Setting | Top of list | Random | Gap |
|---|---|---|---|
| Philadelphia, with condition | 19% | 1% | +18 points |
| Philadelphia, no photos | 1.6-3.4% | 1% | +0.5 to +2.3 points |
| Actur | not measured | not measured | expected near zero |

## 4. Data inventory

| Source | What it gives | Access and quality | Used |
|---|---|---|---|
| [INE table 59531](https://www.ine.es/jaxiT3/Tabla.htm?t=59531), Census 2021 | Empty and rarely-used homes per municipality, from 2020 electricity use | Free API. Real measurement, but old, covid year, no neighbourhoods | Yes |
| [INE census query service](https://www.ine.es/dyngs/DAB/index.htm?cid=1769) | Households per street block (census section) | Free. I did **not** get home or empty-home counts at this level; INE's download links returned "not found" | No |
| [Aragón energy certificates](https://opendata.aragon.es/datos/catalogo/dataset/registro-de-certificacion-de-eficiencia-energetica-de-edificios-de-aragon) | Address, building reference, year, size, date, per dwelling | Free, CC BY 4.0. Only homes sold or rented since 2013 | Yes |
| Catastro (property registry) | Every building and dwelling, year built | Free, but refused connections from my cloud machine. Try from your own computer | No |
| [Zaragoza open data](https://www.zaragoza.es/sede/portal/datos-abiertos/) | District outlines, various city datasets | I found no building-inspection (ITE) results or per-building residents | No |
| OpenStreetMap | Actur outline | Free, ODbL | Yes |
| Mapillary (street photos) | Shutters, neglect | Free token needed. Coverage of Actur **not checked** | No |
| Water, electricity, padrón (register of residents) per home | The signals that would actually work | Private. Catalonia is [building an AI on exactly these](https://www.eldiario.es/catalunya/catalunya-prepara-sistema-ia-identificar-viviendas-vacias_1_13452279.html), for government only | No |

**Paid data:** I found none that clearly fixes this. Listing aggregators such as CASAFARI
(your cloud environment already holds a key; I did not use it) could show homes recently
listed, which are already on the market. Property-registry extracts give owner names,
which is personal data.

### How others do it

- US tools layer a postal vacancy flag with tax-debt and inheritance lists, then verify on foot.
- [Japan, census and city records](https://onlinelibrary.wiley.com/doi/10.1111/tgis.12992): flagged homes were fairly often right, but most empty homes were missed.
- Street-photo AI for [abandoned houses in Detroit](https://www.sciencedirect.com/science/article/abs/pii/S0924271621000915) reports about 80% overall accuracy. That is not precision and not comparable with the table above.

I read search summaries of these, not the full papers.

## 5. Baseline model for Actur

`python run_actur.py` produces (in `data/zaragoza/`, not committed because it has addresses):

- `actur_ranked.csv`: 291 buildings (3,475 certified homes), ranked.
- `field_check_sheet.csv`: 60 top and 60 random buildings, shuffled and unlabelled.
- `python score_field_check.py` turns the filled sheet into precision, gap and range.

**Method:** points for being older, having smaller homes and no recent permit; points for
a high local vacancy rate and visible neglect when known (not available for Actur yet).
**So today the Actur order is just age and size. It is not validated. Do not show it to
anyone as "likely empty".** Buildings missing from the certificate register are missing
from the list.

## 6. What I would do instead

Clever and clean:
1. **Letterbox whole buildings** in Actur: "Own a flat you're not using?" Owners pick themselves.
2. **Ask building administrators and porters to pass your card on** to owners, without giving you names.
3. **Go where empty homes show:** old quarters and villages (several in the province have 30-42% empty; run `python run_spain_areas.py`). Photograph streets and have an AI score shutters and neglect. Check 100 by hand first.
4. **Official auction notices** (subastas.boe.es): public, often empty homes, small numbers. Untested.
5. **Keep every visit result.** After a few hundred you have Spanish labelled examples, and a model can learn from them.

Not worth it: scraping Street View or listing portals (against their terms), watching
windows at night or using obituaries to find heirs (profiling people, a data-protection
risk). Check local letterbox-advertising rules in the legal review.

## 7. Portability

`emptyhomes/core.py` (rules, model, scoring) knows nothing about countries. A new place
needs one file in `emptyhomes/adapters/` that returns: id, year_built, area_m2, stories,
area_vacancy_rate, condition_bad, permits_recent, violations_recent, years_since_sale,
and, if anyone publishes it, which homes were empty.

- **Vancouver: no-go.** The city's 2025 count is 940 vacant properties, 0.46%
  ([news report](https://thinkpol.ca/2026/12/03/vancouver-sends-plan-to-triple-its-empty-homes-tax-back-to-staff-as-tax-breaks-for-unsold-new-homes-more-than-double/)).
  Even 10x lift would be under 5% precision. I found no address-level list.
- **Toronto:** owners declare yearly and undeclared homes are treated as vacant
  ([city page](https://www.toronto.ca/services-payments/property-taxes-utilities/vacant-home-tax/)).
  I found no public per-address list or vacancy count.
- **US:** the best fit. Cities like Philadelphia publish labels, so a model can be trained
  and checked, at least for distressed houses.

## Reproduce

```
pip install -r requirements.txt
python run_philadelphia.py   # section 2
python run_actur.py          # section 5
python run_spain_areas.py    # province and town vacancy
python -m pytest             # needs pytest
```
