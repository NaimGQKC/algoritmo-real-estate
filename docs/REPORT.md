# Empty-home detection in Spain: can free data do it?

Research date: 21 December 2026. Second version. The first said no per-building data
existed for Zaragoza. **That was wrong**; this version replaces it.

**Words used.** *Precision*: of the homes flagged, the share that really are what we claim.
*Lift*: how many times better than picking at random. *Padrón*: the residents register.

## 1. Verdict

**Go for Zaragoza, as a lead list that a person then checks. Not as an "this home is empty" claim.**

Zaragoza publishes, for every building, how many homes it has and what share have
**nobody registered as living there**
([dataset](https://www.zaragoza.es/web/espacio-de-datos/servicio/catalogo/3720),
[city map](https://www.zaragoza.es/sede/servicio/visor-interactivo/user-map/d7f5ab29-c77c-4afd-9dbd-e8e29fba5d62)).
"Nobody's main home" is a good reason to call an owner, even when it is not strictly empty.

**Rest of Spain: promising, not proven.** See section 4.

## 2. How good is it?

| Question | Random home | Top of our list |
|---|---|---|
| Nobody registered there (city data, 2024) | 16% | ~100% of the top 1,000 homes, 89% of the top 5,000 |
| Truly empty | 4.7% (INE, 2020 electricity) | **Not measured. Expect roughly 10-27%** |

Where 10-27% comes from:

- **Ceiling 27%.** INE counts 15,792 empty homes in Zaragoza; 58,685 have nobody registered.
  Even if every empty home were unregistered, that is 27%. Counting barely-used homes too
  (47,100), the ceiling is 80%. (2020 and 2024 figures, so approximate.)
- **Barcelona, checked door to door: 10%.** Inspectors visited 34,852 homes with very low
  water use or nobody registered; 3,609 were empty
  ([city press release](https://ajuntament.barcelona.cat/premsa/2018/03/27/el-cens-dhabitatge-buit-de-barcelona-detecta-un-152-de-pisos-sense-habitar-2/)).
- **El Prat: 18%.** 36 of 200 suspects
  ([Público](https://www.publico.es/sociedad/problema-detectar-pisos-vacios-cataluna-puede-ia-ayudar-movilizarlos.html)).

Those cities had private water data and still got 10-18%. The rest were mostly second homes,
tourist lets, offices, or tenants who never registered. **Anyone promising 80% "truly empty"
from public data is not credible.**

**Target I propose:** 15-25% truly empty before a visit, against about 5% at random.

## 3. What you get now

`python run_zaragoza.py` writes to `data/zaragoza/` (not in git: it lists addresses):

| File | Content |
|---|---|
| `leads_whole_buildings.csv` | 1,406 buildings where nobody at all is registered (2,228 homes) and no home got an energy certificate since 2024, so probably not just sold or let |
| `leads_blocks.csv` | 1,002 blocks of 5+ homes where 40% or more have nobody registered (7,020 homes) |
| `leads_actur.csv` | Actur blocks, ranked. Actur is low: 9.8% unregistered against 17% citywide |
| `field_check_sheet.csv` | 60 top and 60 random buildings, mixed. Fill in, run `python score_field_check.py` |

For blocks, the data gives the share, **not which flat**. `top_floor_with_residents` hints at
empty upper floors. Mailboxes, the porter or the building administrator tell you the flat.

Filtered out: schools, industry, hotels, and isolated plots. Some offices, hotels and
buildings under renovation will remain. A few source figures are inconsistent.

## 4. Other cities

A model trained only on facts the national property registry (Catastro) holds for all of
Spain (age, floors, home sizes, neighbours), tested on parts of Zaragoza it had not seen:

| | Average | Top 1,000 homes | Lift |
|---|---|---|---|
| Nobody registered | 16% | 52% | 3.2x |
| Same, blocks of 5+ homes | 16% | 56% | 3.6x |

So a rougher list is possible where the city publishes nothing. **Not tested outside
Zaragoza**, and Catastro refuses connections from this cloud machine, so it must be
downloaded from a normal computer.

Better: **ask city halls for the same table Zaragoza publishes.** It holds no names, and
there is now a precedent. Valencia publishes residents per block, and Cáceres lists the same
(its server did not answer).

## 5. What I tried that did not work

- **Aerial photos (IGN, free, all Spain).** Blind test, 48 pairs of houses matched on area and
  age: 12% of flagged and 10% of unflagged looked neglected. No signal. It did show that a
  third of flagged "houses" were sheds, warehouses or plots, which led to the filter
  (about 1 in 10 left in dense areas, small sample).
- **Street photos (Panoramax, free).** Photos since mid-2021 lie near only 7% of buildings and
  mostly show pavement or shops. Unusable. Your own photos could still work; untested.
- **Court auctions (subastas.boe.es).** The site forbids automated reading. Browse it by hand.
- **Philadelphia test (first version).** Without condition data, public records gave 1.4-3x
  lift there. `python run_philadelphia.py`. The residents register is a much stronger signal.

## 6. Data inventory

| Source | Gives | Coverage | Status |
|---|---|---|---|
| Zaragoza buildings and padrón | Homes and share unregistered, per building | Zaragoza | Used |
| Zaragoza doors and streets | Addresses | Zaragoza | Used |
| Aragón energy certificates (CC BY 4.0) | Recent sale or letting | Aragón | Used |
| INE table 59531 | Empty homes from electricity use, 2020 | Towns, all Spain | Used |
| Catastro | Age, size, floors, homes | Most of Spain | Unreachable from here |
| Valencia blocks with population | Residents per block | Valencia | Found, not used |
| Euskoregite building inspections | Building inspections, by building | Basque Country | Found, not used |
| Madrid buildings declared in ruin | Addresses | Madrid | Found, not used |
| Water and electricity per home | The strongest signals | - | Private |

**Paid data:** nothing found that clearly beats the residents register.

## 7. Other countries

`emptyhomes/core.py` holds country-independent scoring; each place needs one adapter.
Vancouver counts only 940 vacant homes, 0.46%
([news](https://thinkpol.ca/2026/12/03/vancouver-sends-plan-to-triple-its-empty-homes-tax-back-to-staff-as-tax-breaks-for-unsold-new-homes-more-than-double/)),
and I found no address-level list there or in Toronto. US cities such as Philadelphia publish
vacancy records.

## 8. Before contacting anyone

- For a one-home building this says something about one household. Get the data-protection
  review first, and check the city's reuse conditions.
- Never publish or share the list: it would help burglars and squatters.
- Do not write "we know your home is empty". It is often wrong, and unsettling.
