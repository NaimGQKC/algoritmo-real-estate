# algoritmo-real-estate

Finds homes that are probably nobody's main home, from public data. Starts with Zaragoza.

Read [docs/REPORT.md](docs/REPORT.md) first.

```
pip install -r requirements.txt
python run_zaragoza.py       # ranked leads, written to data/ (kept out of git)
python run_outcomes.py       # test against demolitions and ruins (needs tesseract-ocr-spa, poppler-utils)
python score_field_check.py  # after filling in the field sheet
```
