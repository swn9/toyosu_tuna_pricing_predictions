"""Keep only tuna rows from the Toyosu fish price data, translate to English, and keep only rows with a mid price.

"""
import pandas as pd


RAW_PATH = "initial_data/toyosu_fish_prices.csv" # from  tuna_datapull.py
OUT_PATH = "initial_data/toyosu_fish_mid_en.csv"

SIZE_CLASS = {
    "鮮魚": "fresh fish",            # skipjack, young bluefin (meji)
    "大物": "large fish",            # the other tuna
}

SALES_METHOD = {
    "せり・入札": "auction",
    "相対": "negotiated",
}

# tuna only
PRODUCT = {
    "いんど（冷凍）": "southern bluefin tuna (frozen)",
    "いんど（生鮮）": "southern bluefin tuna (fresh)",
    "かつお": "skipjack tuna",
    "きわだ（冷凍）": "yellowfin tuna (frozen)",
    "きわだ（生鮮）": "yellowfin tuna (fresh)",
    "まぐろ（冷凍）": "bluefin tuna (frozen)",
    "まぐろ（生鮮）": "bluefin tuna (fresh)",
    "めじ": "young bluefin tuna (meji)",
    "めばち（冷凍）": "bigeye tuna (frozen)",
    "めばち（生鮮）": "bigeye tuna (fresh)",
}

ORIGIN = {
    "三重": "Mie",
    "アラスカ": "Alaska",
    "京都": "Kyoto",
    "北海道": "Hokkaido",
    "千葉": "Chiba",
    "各地": "various (domestic)",
    "各地海外込": "various (incl. overseas)",
    "和歌山": "Wakayama",
    "宮城": "Miyagi",
    "宮崎": "Miyazaki",
    "富山": "Toyama",
    "山口": "Yamaguchi",
    "山形": "Yamagata",
    "岩手": "Iwate",
    "島根": "Shimane",
    "徳島": "Tokushima",
    "愛媛": "Ehime",
    "新潟": "Niigata",
    "東京": "Tokyo",
    "沖縄": "Okinawa",
    "海外": "overseas",
    "石川": "Ishikawa",
    "神奈川": "Kanagawa",
    "福井": "Fukui",
    "福岡": "Fukuoka",
    "福島": "Fukushima",
    "茨城": "Ibaraki",
    "長崎": "Nagasaki",
    "青森": "Aomori",
    "静岡": "Shizuoka",
    "高知": "Kochi",
    "鳥取": "Tottori",
    "鹿児島": "Kagoshima",
}

# "brand" (sub-type / grade label) is blank for every tuna row, so the column is dropped.

TRANSLATIONS = {
    "size_class": SIZE_CLASS,
    "sales_method": SALES_METHOD,
    "product": PRODUCT,
    "origin": ORIGIN,
}


def load_clean(path=RAW_PATH):
    df = pd.read_csv(path, encoding="utf-8-sig")

    # all same market and seafood, drop these
    df = df.drop(columns=["category", "market", "market_id"])
    # keep only tuna
    df = df[df["product"].isin(PRODUCT)].copy()
    # drop brand - don't know what this means
    df = df.drop(columns=["brand"])

    # translate every Japanese column - claude translations 
    for col, mapping in TRANSLATIONS.items():
        #don't let any missed translations slip through 
        missing = set(df[col].dropna().unique()) - set(mapping)
        if missing:
            raise ValueError(f"No translation for {col} values: {missing}")

        # map to dicts 
        df[col] = df[col].map(mapping)

    # keep only rows with a mid price
    df = df[df["mid"].notna()].copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["product", "origin", "sales_method", "date"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    clean = load_clean()
    clean.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH}: {clean.shape[0]:,} rows x {clean.shape[1]} columns")
