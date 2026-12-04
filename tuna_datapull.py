"""Download Tokyo Central Wholesale Market fish prices + volumes and save the Toyosu rows.

Writes initial_data/toyosu_fish_prices.csv
"""
import sys
import pandas as pd

YEARS = [2020,2021,2022, 2023, 2024, 2025, 2026]   # fiscal-year folders on the open-data site
URL = "https://www.opendata.metro.tokyo.lg.jp/shijyou/{y}/result_price_fish.csv"
QTY_URL = "https://www.opendata.metro.tokyo.lg.jp/shijyou/{y}/result_quantity_fish.csv"
OUT_PATH = "initial_data/toyosu_fish_prices.csv"

COLUMNS = {
    "分類": "category", "市場": "market", "水産市場ID": "market_id", "日付": "date",
    "種別": "size_class", "品名": "product", "販売方法": "sales_method",
    "産地": "origin", "銘柄": "brand", "高値(円)": "high", "中値(円)": "mid", "安値(円)": "low",
    "卸売数量(kg)": "volume_kg",
}

# no origin/brand on volume data, same product on same day but from different places have one aggregate total kg
JOIN_KEYS = ["market", "date", "size_class", "product", "sales_method"]


def download(url_template, label):
    frames = []
    for y in YEARS:
        print(f"Downloading {label} fiscal year {y} ...")
        frames.append(pd.read_csv(url_template.format(y=y)))
    df = pd.concat(frames, ignore_index=True).rename(columns=COLUMNS)
    df["date"] = pd.to_datetime(df["date"])
    return df[df["market"] == "豊洲"]            # Toyosu Market only


def pull(out_path=OUT_PATH):
    prices = download(URL, "prices")
    qty = download(QTY_URL, "volumes")

    qty = qty.groupby(JOIN_KEYS, as_index=False)["volume_kg"].sum()
    df = prices.merge(qty, on=JOIN_KEYS, how="left", validate="many_to_one")
    
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    
    print(f"Wrote {out_path}: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


if __name__ == "__main__":
    pull()
