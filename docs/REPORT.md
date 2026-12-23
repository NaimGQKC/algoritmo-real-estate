# Empty-home detection in Spain: can free data do it?

Research date: 22 December 2026. Ninth version. The first wrongly said Zaragoza had no
per-building data. The second oversold the list; section 7 says what was wrong.

**Words used.** *Precision*: of the homes flagged, the share that really are what we claim.
*Lift*: how many times better than picking at random. *Padrón*: the residents register.

## 1. Verdict

**Good for finding candidates in Zaragoza. Not proof that a home is empty.**

- It **catches** homes that are really empty: every one-home building later approved for
  demolition or declared a ruin (20 of 20) already had nobody registered.
- It also flags homes that are **not** empty. A first estimate says roughly 1 in 3 of the best whole
  buildings (grade A) is visibly abandoned, 26 times the city average. The range is wide: 21-77%.
- **To sell single flats to families, use `field_app.html`**: 564 ordinary blocks in 68 walks. In a
  backtest, flats in blocks picked this way came to market 1.6 times as often as average, and 2.2 times
  as often as in similar-size flats where nearly everyone is registered. See "What sells" below.
- For investors or developers, start with `leads_best.csv`: 25 buildings (173 homes) where the council, neighbours or both
  point to abandonment, checked by hand. Then grade A: whole buildings of 4+ homes with nobody registered (116 buildings, 763 homes).
- The next big step is water data. See section 5.

## 2. How good is it?

Source: for every building, Zaragoza publishes the number of homes and the share with nobody
registered ([dataset](https://www.zaragoza.es/web/espacio-de-datos/servicio/catalogo/3720)).

### Test against real outcomes

The planning council's minutes name buildings approved for demolition or full renovation, or
declared a ruin. I read 2024-2026 (many are scans), chose the cases before looking at our data,
then compared. `python run_outcomes.py`.

| Decision | Buildings | Nobody registered before | Similar buildings (size, age) |
|---|---|---|---|
| Demolition or ruin, one-home buildings | 20 | **100%** (83-100%) | 29% |
| Demolition or ruin, all | 32 | 75% (57-89%) | 20% |
| Full rebuild of a block | 9 | 56% (21-86%) | 4% |
| Renovation of a house | 13 | 54% (25-81%) | 26% |

Buildings with nobody registered were about **8 times** more likely than average to get such a
decision (2.3% against 0.27%), and about 30 times more than buildings under 40% unregistered.

Limits: 54 buildings, after dropping 9 addresses by hand (not homes, or unclear; listed in
`data/zaragoza/planning_excluded.txt`, not in git); demolished homes are the easy cases; one case was already known to me;
at least one address is probably matched to the wrong street, which counts against us.
This measures how many empties we catch, **not how many of our leads are empty**.

### It is stable over time

Share of homes with nobody registered, in street blocks without new buildings:

| Blocks at, in 2024 | 2013 (households, rougher) | 2024 | 2025 |
|---|---|---|---|
| under 10% | 10% | 7% | 7% |
| 40% or more | 53% | 52% | 49% |

New buildings do fill up (43% to 32% in a year), so they are now removed.

### Whole buildings are the strongest leads

If each home were unregistered independently, how many buildings would be fully unregistered
by coincidence? (Model fitted on the other buildings, allowing for differences between them.)

| Homes in building | Fully unregistered | Expected by coincidence | Not coincidence |
|---|---|---|---|
| 2 | 74 | 39 | 47% |
| 3 | 28 | 9 | 69% |
| 4-5 | 57 | 7 | 88% |
| 6 or more | 59 | 3 | 96% |

"Not coincidence" means something affects the whole building. That can be emptiness, but also an
undetected office, tourist use, squatting, or an error in the source.

### Official signs of neglect

I looked up every building in the council minutes since 2020: ruin, orders to seal openings or
clear waste, works done by the city at the owner's cost, fines, lapsed licences, or a demolition
or rebuild project.

| Leads | Buildings | With a sign | Similar buildings |
|---|---|---|---|
| Whole building, 4+ homes (A) | 116 | **23%** | 1.7% |
| Whole building, 2-3 homes (B) | 102 | 4% | 1.0% |
| One-home building (C) | 1,106 | 4% | 0.4% |
| Blocks 40-99% unregistered | 878 | 2.5% | 1.1% |

So roughly a quarter of grade A has official support, about 14 times more than similar buildings.
No sign does not mean lived in: most empty homes never reach the council. The text rules are
imperfect. Of the first 22 "neglected" leads they produced, I removed 7 after reading the text.

### What neighbours say

Zaragoza publishes residents' complaints as open data. I took every one naming an exact address,
read them, and noted which called a building or flat empty **before** looking at the register.
No demolitions involved.

| Neighbours say | Buildings | Nobody registered | Similar buildings |
|---|---|---|---|
| Whole building abandoned | 25 | **56%** (35-76%) | 14% |
| Squatted | 7 | 14% | 3% |
| One flat empty in a block | 9 | 11% | 1% |

So the register catches about half of the abandoned buildings. It misses those where one person is
still registered, and it cannot point to a single empty flat in a block. Some complaints are years
older than the 2024 register, which lowers the match.

### How many are truly empty?

**First estimate, from two witnesses.** The council and the neighbours each spot some abandoned
buildings. The less the two lists overlap, the more both must have missed (the method used to count
fish in a lake).

| Leads | Council | Neighbours | Both | Estimated abandoned |
|---|---|---|---|---|
| All 20,301 buildings | 95 | 25 | 9 | 1.2% |
| Whole building, 4+ homes (A) | 16 | 8 | 3 | **32%** (21-77%) |
| Whole building, 2-3 homes (B) | 2 | 2 | 0 | about 8%, too few cases |
| One-home building (C) | 7 | 3 | 1 | about 1%, too few cases |

Read it with care. It rests on 3 buildings seen by both. It counts *visible* abandonment, so tidy
empty homes are not included. And complaints can trigger council orders, which makes it too low.
The council side uses text rules that were hand-checked only for the shortlist.

Outside evidence, all from lists that also used other data:

| Signal | Truly empty | Source |
|---|---|---|
| Low water, or nobody registered, or bank-owned (103,864 homes visited) | about 9-10% | [Barcelona 2019](https://beteve.cat/economia/10000-habitatges-buits-barcelona/) |
| Register, monthly water and building data together | 53% | [Wakayama, Japan](https://isprs-annals.copernicus.org/articles/VI-4-W2-2020/1/2020/isprs-annals-VI-4-W2-2020-1-2020.pdf) |
| Same kind of data, checked in the field, top 200 | 65% | [Japan, MLIT 2025](https://www.mlit.go.jp/links/wp-content/uploads/LINKS-SOMA-Technical-Report_2025.pdf) |

In Barcelona about **70% of the homes visited were somebody's usual home**. So the main error is
people living there without registering, not second homes or offices. For single flats, expect
nearer 10% than 50%. Whole buildings should do better, but nobody has measured by how much.

On average over *all* unregistered homes in Zaragoza, at most about 27% can be strictly empty
(15,792 empty by electricity use in 2020; 58,685 unregistered). That caps the average, not the
best leads.

### What sells

An agent needs homes that are empty *and* sellable. You need an energy certificate to sell or let,
and Aragon publishes them flat by flat, so we can see roughly when a flat came to market. A model
learned from certificates up to January 2025 and was tested on the next 18 months.

| Blocks of 5+ homes | Flats | Came to market in 18 months |
|---|---|---|
| All | 310,449 | 3.1% |
| Family-size flats (65+ m2, built since 1950) | 238,795 | 2.7% |
| Family-size, under 10% unregistered | 96,735 | 2.2% |
| Family-size, 20-60% unregistered | 46,487 | 3.6% |
| **The same, best 30% by the model (our list)** | 8,203 | **4.9%** |

Against buildings of the same size, age and flat size, more unregistered homes means more flats
coming to market, but only up to a point:

| Unregistered | 0-10% | 10-20% | 20-30% | 30-40% | 40-60% | 60-100% |
|---|---|---|---|---|---|---|
| Times similar buildings | 0.89 | 1.05 | 1.10 | 1.14 | 1.00 | **0.56** (0.37-0.77) |

So the emptiest buildings are the worst for selling single flats. Limits: a certificate can be for
letting, not only selling. This measures flats coming to market, **not** flats being empty. The
20-60% range was chosen while looking at the same 18 months, so expect a slightly smaller gain in
future. `python run_market.py`, `python run_family.py`.

The ranking inside the family blocks held up in all four periods since 2020. The best 30% came to market
1.37, 1.14, 1.15 and 1.35 times as often as family blocks overall. Learning from 3 or 4.5 years instead of
1.5 did not improve this, so the model keeps the short history.

Flats certified in 2024 were about 21 points more likely to have nobody registered: new people who had
not signed up yet. The page lists those doors so they can be left for last.

### Which exact flat

The city publishes the highest floor with registered residents in each building. Energy certificates
name single flats, with floor and door. So a certified flat above that floor has nobody registered.

The floor numbers of the two sources can disagree. In buildings where (almost) everyone is registered
no flat should be above the line, so the 1.7% of buildings where it happens shows the mistake rate:

| Homes unregistered in the building | Buildings with a flat above the line | Chance the hit is right |
|---|---|---|
| 0-5% | 1.7% | mistakes only |
| 20-30% | 3.9% | 56% |
| 30-40% | 7.8% | 78% |
| 40-60% | 14.9% | 89% |
| 60% or more | 30.7% | 94% |

After removing tourist, commercial, new and run-down buildings: **384 named flats, 159 of them 65 m2
or more** (125 buildings, 21 walks). On average about 82% should really have nobody registered. That is
**not** the share that is empty, which only visits can tell. 22 of the 159 were on the market in 2025-26
and may be taken.

Limits: only flats with a certificate can be named, and only above the line. For lower floors, flat size,
energy rating and certificate date add almost nothing (AUC 0.798 to 0.806, where 0.5 is guessing and 1 is
perfect), so the doors there are not ranked. The property register (Catastro) lists every door in every
building and would name many more, but it blocks our server. Its bulk file has to be downloaded by a person.

### Which patterns point to a really empty home

The register cannot tell an empty home from a second home or an unregistered tenant. Spain's 2011 census
can: INE publishes an anonymous sample of 21,349 homes in Zaragoza city with that answer. In buildings of
4 or more homes, 10.7% were empty and 3.6% were second homes.

| Pattern | Finding | Used? |
|---|---|---|
| Age | Empty in 2011: 30% if built by 1940, 13% in the 1960s, 5% in the 1980s | Yes |
| Lift | Empty: 16% without, 9% with | Only through age and height; we have no lift data per building |
| Top floors | Without residents 1.5 times more than chance (1.0-2.1) before 1970 with 6+ floors. Not in other groups | As a hint |
| Ground floors | Buildings with a ground-floor home have 0.3 *fewer* unregistered homes (0.2-0.5) than similar ones | Lower floors are not emptier |
| Flat size, energy rating, certificate date | Almost no help for one flat | No |

Checks on data the census model never saw: it follows the unregistered share per street block in 2024
(correlation 0.55) and finds buildings with reports of neglect (AUC 0.68, where 0.5 is guessing).

The census gives the pattern. The level comes from INE's 2020 count of homes with almost no electricity use
(15,792), because 2011 was the bottom of the housing crash. Homes built after 2000 are treated like the
1990s, since many stood unsold in 2011. Result, for a home with nobody registered:

| Built | to 1940 | 1940s | 1950s | 1960s | 1970s | 1980s | 1990s | 2000-20 |
|---|---|---|---|---|---|---|---|---|
| Estimated chance it is empty | 47% | 36% | 34% | 36% | 30% | 22% | 27% | 28% |

For the 159 named family flats this gives 31% on average and 44% for the best 50 **in 2024**, the year of
the register. That is out of date: see "Empty flats do not stay empty" below. **Today it is about 15% and
21%**, against 5% for an average flat in the city. These are estimates, not measured hits. They assume that the 2011 pattern still
holds and that named flats behave like other unregistered ones.

Walks are now ordered by likely empty flats as well as by how well a block sells. The cost: in the backtest
the first 3,000 flats came to market 1.6 times the average instead of 1.7.

Save the page's results as `data/zaragoza/door-results.csv` and run `run_family.py`: it compares what you
found with what was expected and moves all the chances up or down.

`python run_patterns.py` repeats the tests.

### Empty flats do not stay empty

The register per building is from 2024 and no newer one is published. Two cities show how fast such a list
ages. In Bilbao, 4,397 of the 8,709 empty homes listed in 2016 were still listed in 2018
([city plan, 2025](https://www.euskadi.eus/contenidos/informacion/_zte_municipios/es_def/adjuntos/Bilbao_es.pdf)).
In Santiago, 4,547 of the 5,814 homes with nobody registered and little water in 2025 were already so in 2024
([elDiario.es](https://www.eldiario.es/galicia/ayuntamiento-sospecha-diez-viviendas-santiago-vacia-consumos-minimos-nadie-censado_1_13633687.html)).
Both mean that **about a quarter changes every year**. So the chance for a named flat was halved, from 31% to
15%. Counts per block are not changed, because one flat fills while another empties. It is a rough rule: homes
that have been empty for years probably stay so longer. A newer building file from the city would be the
cheapest real improvement; the water request now asks for it.

### Is the total right?

The level rests on INE's electricity count. In Bilbao that count can be checked: INE says 9,179 empty homes in
2020, and the city's own match of register and water meters says 8,261 at the end of 2019 (same city plan). Only 10% apart.

### More patterns: the 2021 census

INE's 2021 sample has 31,589 usable flats in Zaragoza, with the size of each one. It says main home or not, but
not whether the rest are empty. Share that is nobody's main home:

| Built | to 40 m2 | 40-50 | 50-60 | 60-70 | 70-80 | 80-90 | 90-110 | 110-140 | over 140 |
|---|---|---|---|---|---|---|---|---|---|
| to 1960 | 27% | 27% | 24% | 26% | 24% | 25% | 26% | 26% | 34% |
| 1961-80 | 30% | 20% | 16% | 14% | 15% | 13% | 15% | 14% | 25% |
| 1981-2020 | 35% | 30% | 20% | 14% | 12% | 9% | 11% | 10% | 12% |

- It predicts which **buildings** have unregistered homes better than the 2011 file (correlation 0.40 against
  0.35). But the city already publishes that figure per building, so it adds nothing to the leads.
- It does **not** pick the right **door**. Among 7,209 top-floor flats the size pattern had no strength (-0.14,
  range -0.68 to 0.40, where 1 would mean "as in the census").

### Throwing every signal at it

32 more signals, most of them new open data per street block: lift, crowding, single-person homes, over-80s, people
over 85 in 2013 (possible inheritances), income, last renovation, tourist lets, distance to the campus, lived-in
homes lost in a year, reports of neglect nearby, and so on. `python run_signals.py`, `results/zaragoza_signals.csv`.

| Question | Signals that beat luck | Does using them all help? |
|---|---|---|
| Which buildings have unregistered homes? | 26 of 32 | Not needed: we already know the number |
| Which flats come to market, whole city? | 17 of 32, one by one | No. Best 10%: 1.54 times average against 1.59 without them; 1.33 against 1.31 in the period before |
| Which **family blocks** come to market? | **0 of 32** | No |
| Which buildings are neglected? | 0 of 32 | Only "other reports nearby" helps (AUC 0.64 to 0.74), and those are the hard-to-sell ones |

So none was added. The register, building age and past certificates already carry what these signals know.
The block figures are from 2024, so for the test periods they are slightly "from the future". That can only
flatter the signals, and they still failed.

Two ideas for naming more flats also failed: penthouses (only 9 certificates say so), and correcting the floor
number in buildings with a "principal" floor (it would call the top flat empty in 37% of nearly full buildings).

### Investors: whole buildings beat single flats

`python run_investor.py`, `results/zaragoza_investor.csv`. Later projects = demolition, ruin, full rebuild or
renovation decided since 2024, or a new-build or renovation energy certificate. "Similar" = same size and age.

| Nobody registered in 2024 | Buildings | Later project | Similar buildings | Times (range) |
|---|---|---|---|---|
| 4+ homes | 133 | 6.0% | 0.6% | **9.7** (3.6-16.6) |
| 1 home | 1,290 | 2.4% | 0.8% | 3.0 (2.0-4.1) |
| 4+ homes, only 40-99% unregistered | 1,150 | 0.5% | 0.3% | 1.5 (0.5-2.9) |

Limits: only 8 projects behind the 9.7; most of these decisions are also in the outcome test above, so this is not
new proof. It shows something is going on with the building, not that it is empty today or for sale.

**Ranking zones does not work.** The fifth of buildings in the zones (250 m squares) with most empty-looking buildings
holds 27% of later projects. Taking the zones with most old buildings holds 26%. So sell buildings, not "hot areas".

### Energy certificates, tested against neighbours

One-home buildings are the only place where the register answers for the exact home. Houses certified in the
two years **after** the register had nobody registered in 33% of cases, against 22% for their 10 nearest houses of
similar age without a certificate: **1.5 times** (1.2-1.7). Houses certified in the two years before: 1.1 (0.9-1.4), no clear
effect. So homes are often empty before they are certified for sale or rent. For flats the same test shows little.
A certificate also means the owner is already moving, perhaps with another agent, so speed matters.

The property reference is also published in Madrid, Catalonia, Valencia province and Castilla y León. Catalonia adds the
reason (sale or rent). Valencia gives the expiry date only, normally 10 years after issue.

## 3. What you get now

`python run_zaragoza.py` writes to `data/zaragoza/` (not in git: it lists addresses):

| File | Content |
|---|---|
| `field_app.html` | **For daily use.** Opens on a phone: walks, mailboxes to look for, doors to leave for last, buttons to record what you find |
| `leads_exact.csv` | 384 named flats with nobody registered: floor, door, size and how sure we are |
| `leads_family.csv` | The same 564 blocks (2,479 unregistered flats) as a table |
| `leads_investor.csv` | 194: 141 blocks of small flats that sell, 28 whole buildings, 25 run-down buildings |
| `leads_investor_buildings.csv` | From `run_investor.py`. 104 whole buildings of 4+ homes (678 homes) and 720 small buildings in groups of 3 or more side by side, without known projects |
| `leads_best.csv` | Run-down buildings: 25 buildings, 173 homes, with the reason and date. Older signs may be out of date |
| `leads_whole_buildings.csv` | 1,324 buildings, 2,101 homes. Grade A: 4+ homes (116 buildings, 763 homes). B: 2-3 homes (102). C: one home (1,106) |
| `leads_blocks.csv` | 878 blocks of 5+ homes with 40% or more unregistered (5,387 homes). Gives the share, **not which flat** |
| `leads_actur.csv` | Actur blocks, ranked. Actur is low: 9.8% unregistered against 17% citywide |
| `removed_leads.csv` | 376 buildings taken out, with the reason: new, no address, commercial, tourist lets or hotel, or sold or let since 2024 |
| `field_check_sheet.csv` | 90 buildings: 30 whole, 30 blocks, 30 random, mixed. Fill in, run `python score_field_check.py` |

**The field check is the only way to get the true percentage.**

## 4. Other cities

**Properties with no known owner, all Spain.** When nobody seems to own a property, the state must
publish an investigation in the official gazette (BOE). `python run_ownerless.py` collects them:
488 since 2018. Most are farmland or plots; 41 are urban properties not described as plots, 17 of
them clearly homes or buildings, with cadastral reference and usually the street. None of the 41 is in Zaragoza. Few, but the only official "no known owner" list we found. If no owner appears the state
takes the property and usually auctions it, so there is often no owner to call.

A model using only national property registry facts, tested on parts of Zaragoza it had not seen,
finds unregistered homes 2.7 times better than random. But **simply taking the oldest buildings
first gives 2.9 times**. So the model adds nothing useful yet; without a city's register data,
sort by age. (An earlier 3.2x was inflated by new buildings.) Not tested outside Zaragoza.

INE publishes tourist lets per census section for all Spain
([files](https://www.ine.es/experimental/viv_turistica/experimental_viv_turistica.htm)). In
Zaragoza they equal only 2% of unregistered homes, so they are a small problem there.

### What would better data buy us?

Measured in Syracuse (US), the only city found that publishes water on/off **and** which houses its inspectors list as
empty. Houses of 1-3 homes. `python run_syracuse.py`, `results/syracuse_*.csv`.

| Which homes | 2017 | 2019 | 2024 | 2026 |
|---|---|---|---|---|
| All homes | 5% empty | 4% | 3% | 4% |
| Owner lives elsewhere | 10% | 8% | - | - |
| Owner elsewhere + unpaid water bill | 9% | 5% | - | - |
| Owner elsewhere + unpaid tax | 25% | 16% | - | - |
| **Water off** | **74%** | **76%** | **68%** | **77%** |
| Water off, better half by value | 70% | 70% | 52% | 61% |

- In the better half by value (the sellable homes), out of the top 100 picks: 5-8 are empty with free facts, **13-16 with
  unpaid tax and water bills added, 60-80 with water added**. (An earlier version of this report said 21-28 for unpaid
  bills. That was one lucky split of the data; these are averages over 8 splits, and a second kind of model agrees.)
- **It also sees ahead.** Of homes with the water off that were not yet listed as empty, 36-51% were listed in a later
  file, against 1-4% of homes with the water on.
- **Door visits alone do not fix weak data.** After 1,000 random visits the model without water had 7-9 empty homes in its
  top 100. With water, 300 visits gave 66-71 on average, though single runs varied a lot (6-85).

Limits: another country, houses rather than flats, and "empty" means listed by inspectors, who miss some homes and may
notice a cut-off supply. In Spain empty flats often keep their water contract, so very low use matters more than "off".
Field checks in Japan with water data gave 53-65% and Belgium 49-67% (below), so **50-65% is a fair target, not a promise**.

### Can public stand-ins replace water, electricity and unpaid bills?

**Only a small part.** The lift comes from the real data, and the closest European study shows the same.

- **Belgium did our project with real meters** ([Herstal study](https://orbi.uliege.be/handle/2268/294409)): flagged addresses
  were checked on the street. Nobody registered: 17% confirmed empty (we estimate about 15% for our named flats). Nobody
  registered **and** very low water or electricity: 49% (20 of 41), or 20 of 30 leaving out addresses that no longer
  exist or could not be judged. Small numbers. Both signs together caught only 20 of the 66 empty homes found.
- **What that could mean for our 384 named flats** (rough, if Zaragoza behaved the same): about 50 would show very low
  use and about 25 of those would be empty.
- **Signs of life, Syracuse 2024.** Rubbish pick-up requests, other requests to the city, building permits, rental checks
  and live-in tax discounts, as a stand-in for a running tap. Better half by value, top 100: 3 empty with free facts, 5-6
  with signs of life, 12 with complaints about the outside added, 60 with real water data. (The second kind of
  model swings too much from split to split to separate the stand-ins.)
- **Closed shutters in free street photos (Panoramax).** 52 photos taken near buildings and pointing at them: in only about
  10 could the upper windows be judged. Too few to test, so the hidden answers were left unopened. The idea is
  still open with the agent's own photos.
- **Not found for Zaragoza:** heat-loss flights, building-inspection lists, water or electricity use below postcode level.

`python run_syracuse.py`, `results/syracuse_steps.csv`.

What others do: US data firms lean on the postal service, which flags an address after 90 days without
delivery ([HUD](https://www.huduser.gov/portal/sites/default/files/pdf/2018-USPS-FAQ.pdf)). Correos sells no such flag. In
Savannah, letting local experts pick the 300 examples a model learned from raised its agreement with field surveys from 23%
to 64% for buildings ([study](https://arxiv.org/pdf/2407.11138)). So door results should feed the model.

## 5. How to push the percentage up

1. **Blind test with the water company:** they return totals only. Draft: [BLIND_TEST.md](BLIND_TEST.md).
   Then **ask the city for water data as counts per building.** Every project we found with a checked
   50-65% used water data. Draft: [WATER_DATA_REQUEST.md](WATER_DATA_REQUEST.md). No open small-area
   water data was found for any Spanish city.
2. **Do the field check**, so we know the real number and can train on it.
3. **Get a newer building file** (ours is from 2024). Included in the water request.
4. **Electricity by postcode (Datadis).** Needs a free personal account. Helps compare
   neighbourhoods, not buildings.

## 6. What I tried that did not work

- **Aerial photos (IGN, free, all Spain).** Blind test, 48 pairs of houses matched on area and
  age: 12% of flagged and 10% of unflagged looked neglected. No signal. It did show that a
  third of flagged "houses" were sheds, warehouses or plots, which led to the filter
  (about 1 in 10 left in dense areas, small sample).
- **Roofs from the air, second try.** Blind rating of 144 buildings of 3+ homes: 13 of my 20 "bad roofs"
  were leads, against 11 expected by chance. No clear signal.
- **Machine learning on all signals.** Trained on council and neighbour evidence and tested on other
  areas: 13 confirmed neglected buildings in its top 50, against 9 for "nobody registered, biggest
  first"; 17 each in the top 100. Not worth the complexity yet.
- **Vacant shops (3,824 listed).** Homes above them are 22% unregistered against 19-20% in similar
  buildings. Too weak.
- **Street photos (Panoramax, free).** Photos since mid-2021 lie near only 7% of buildings and
  mostly show pavement or shops. Unusable. Your own photos could still work; untested.
- **Court auctions (subastas.boe.es).** The site forbids automated reading. Browse it by hand.
- **Philadelphia test (first version).** Without condition data, public records gave 1.4-3x
  lift there. `python run_philadelphia.py`. The residents register is a much stronger signal.
- **Noise map with "people per building" (Zaragoza 2025).** The figure is estimated from the number
  of homes, never zero. Useless here.
- **Works licence feed (Zaragoza).** Listed as open, but the server returns an error. The planning
  minutes replaced it.

## 7. What earlier versions got wrong

- "~100% of the top 1,000 homes" was circular: the list was sorted by that same figure.
- It said most homes that turned out not empty were second homes, lets or offices. In Barcelona
  most were lived in.
- It said El Prat used water data. The article does not say so.
- About 1 in 10 leads were new buildings, tourist flats, commercial or badly matched addresses.

## 8. Data inventory

| Source | Gives | Coverage | Status |
|---|---|---|---|
| Zaragoza buildings and padrón | Homes and share unregistered, per building | Zaragoza | Used |
| Zaragoza doors and streets | Addresses | Zaragoza | Used |
| Aragón energy certificates (CC BY 4.0) | Recent sale or letting | Aragón | Used |
| INE table 59531 | Empty homes from electricity use, 2020 | Towns, all Spain | Used |
| City lodging list | Hotels and tourist lets, by address | Zaragoza | Used (about 1 in 8 addresses not matched) |
| City blocks 2013, 2024, 2025 | Lived-in homes per street block | Zaragoza | Used |
| Planning council minutes | Demolitions, ruins, renovations, neglect orders | Zaragoza | Used as the test and to explain leads |
| Residents' complaints | Text, date, some addresses; 2013-2026 | Zaragoza | Used as a test and to find leads |
| BOE ownerless investigations | Address, size, cadastral reference | Spain | Used (`run_ownerless.py`) |
| Rent deposits by street, to 2018 | How much a street is rented | Aragón | Looked at, not used |
| INE 2021 census sample | Main home or not, by size, age and floors | Spain | Used as a test |
| City block figures 2024: homes, lifts, ages, income | Averages per block | Zaragoza | Tested, no gain |
| Water, waste and property tax registers | The strongest signals | Zaragoza | Restricted. Can be requested as counts |
| Catastro | Age, size, floors, homes | Most of Spain | Unreachable from here |
| Valencia blocks with population | Residents per block | Valencia | Found, not used |
| Euskoregite building inspections | Building inspections, by building | Basque Country | Found, not used |
| Madrid buildings declared in ruin | Addresses | Madrid | Found, not used |
| Water and electricity per home | The strongest signals | - | Private |

**Paid data:** nothing found that clearly beats the residents register. Water data would, and it is not for sale.

## 9. Other countries

`emptyhomes/core.py` holds country-independent scoring; each place needs one adapter.
Vancouver counts only 940 vacant homes, 0.46%
([news](https://thinkpol.ca/2026/12/03/vancouver-sends-plan-to-triple-its-empty-homes-tax-back-to-staff-as-tax-breaks-for-unsold-new-homes-more-than-double/)),
and I found no address-level list there or in Toronto. US cities such as Philadelphia publish
vacancy records.

## 10. Before contacting anyone

- For a one-home building this says something about one household. Get the data-protection
  review first, and check the city's reuse conditions.
- Never publish or share the list: it would help burglars and squatters.
- Do not write "we know your home is empty". It is often wrong, and unsettling.
