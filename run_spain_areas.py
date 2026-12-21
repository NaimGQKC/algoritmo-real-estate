"""Where in a province are homes most often empty? INE Census 2021, table 59531."""
import sys

import pandas as pd
import requests

TABLE = "https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/59531?nult=1"


def load() -> pd.DataFrame:
    rows = {}
    for series in requests.get(TABLE, timeout=300).json():
        area, _, measure = series["Nombre"].rpartition(", ")
        if series["Data"]:
            rows.setdefault(area, {})[measure] = series["Data"][0].get("Valor")
    df = pd.DataFrame.from_dict(rows, orient="index")
    df["empty_share"] = df["Viviendas vacías"] / df["Viviendas totales"]
    return df


if __name__ == "__main__":
    province = sys.argv[1] if len(sys.argv) > 1 else "50"  # 50 = Zaragoza
    df = load()
    towns = df[df.index.str.match(rf"{province}\d{{3}} ")]
    columns = ["Viviendas totales", "Viviendas vacías", "empty_share"]
    total = df[df.index.str.match(rf"{province} ")]
    print(total[columns].to_string())
    print("\nCity:\n", towns[towns.index.str.startswith(f"{province}297")][columns].to_string())
    print(f"\n{len(towns)} towns listed, median empty share {towns.empty_share.median():.1%}")
    print(towns[towns["Viviendas totales"] >= 1000].nlargest(10, "empty_share")[columns].to_string())
