"""Find properties in Spain that have no known owner. Usage: python run_ownerless.py [since]"""
import pathlib
import sys

from emptyhomes.adapters import spain_ownerless as ownerless

if __name__ == "__main__":
    folder = pathlib.Path("data/spain")
    table = ownerless.download(folder, sys.argv[1] if len(sys.argv) > 1 else "2018-01-01")
    best = ownerless.leads(table)
    best.to_csv(folder / "ownerless_leads.csv", index=False)
    print(f"{len(table)} investigations, {len(best)} look like homes or buildings in towns")
