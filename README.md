# algoritmo-real-estate

Finds homes that are probably nobody's main home, from public data. Starts with Zaragoza.

Read [docs/REPORT.md](docs/REPORT.md) first.

```
pip install -r requirements.txt
python run_zaragoza.py       # ranked leads, written to data/ (needs tesseract-ocr-spa, poppler-utils)
python run_market.py         # backtest: which blocks have flats coming to market
python run_patterns.py       # which patterns point to an empty home (2011 and 2021 census, floors)
python run_family.py         # family and investor leads, plus a page for your phone
python run_investor.py       # investor leads: whole empty-looking buildings, and groups side by side
python run_signals.py        # tests 32 more signals (none improves the leads)
python run_syracuse.py       # what water, owner and debt data would add, measured in a US city
python make_blind_test.py    # two groups of flats for the water company to compare
python run_ownerless.py      # properties with no known owner, all Spain (slow)
python run_outcomes.py       # test against demolitions and ruins
python score_field_check.py  # after filling in the field sheet
```
