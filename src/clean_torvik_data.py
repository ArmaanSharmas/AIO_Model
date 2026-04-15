import re
import pandas as pd


def safe_float(value):
    try:
        return float(str(value).strip())
    except Exception:
        return None


def clean_torvik_raw(file_path: str) -> pd.DataFrame:
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Split on tabs/newlines and remove empty tokens
    tokens = [tok.strip() for tok in re.split(r"[\t\n]+", text) if tok.strip()]

    rows = []
    i = 0

    # Expected token order per player:
    # 0  RK
    # 1  Class
    # 2  Height
    # 3  Player
    # 4  Team
    # 5  Conf
    # 6  MIN%
    # 7  PRPG!
    # 8  BPM
    # 9  ORTG
    # 10 USG
    # 11 EFG
    # 12 TS
    # 13 OR
    # 14 DR
    # 15 AST
    # 16 TO
    # 17 BLK
    # 18 STL
    # 19 FTR
    # 20 2P made-attempt
    # 21 2P%
    # 22 3P/100
    # 23 3P made-attempt
    # 24 3P%

    while i + 24 < len(tokens):
        try:
            if tokens[i].isdigit():
                row = {
                    "rk": int(tokens[i]),
                    "class": tokens[i + 1],
                    "height": tokens[i + 2],
                    "player": tokens[i + 3],
                    "team": tokens[i + 4],
                    "conference": tokens[i + 5],
                    "min_pct": safe_float(tokens[i + 6]),
                    "prpg": safe_float(tokens[i + 7]),
                    "bpm": safe_float(tokens[i + 8]),
                    "ortg": safe_float(tokens[i + 9]),
                    "usg": safe_float(tokens[i + 10]),
                    "efg_pct": safe_float(tokens[i + 11]),
                    "ts_pct": safe_float(tokens[i + 12]),
                    "orb_rate": safe_float(tokens[i + 13]),
                    "drb_rate": safe_float(tokens[i + 14]),
                    "ast_rate": safe_float(tokens[i + 15]),
                    "tov_rate": safe_float(tokens[i + 16]),
                    "blk_rate": safe_float(tokens[i + 17]),
                    "stl_rate": safe_float(tokens[i + 18]),
                    "ftr": safe_float(tokens[i + 19]),
                    "twop_made_att": tokens[i + 20],
                    "twop_pct": safe_float(tokens[i + 21]),
                    "threep_per100": safe_float(tokens[i + 22]),
                    "threep_made_att": tokens[i + 23],
                    "threep_pct": safe_float(tokens[i + 24]),
                }
                rows.append(row)
                i += 25
            else:
                i += 1

        except Exception:
            i += 1

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    # Clean strings
    df["player"] = df["player"].astype(str).str.strip()
    df["team"] = df["team"].astype(str).str.strip()
    df["conference"] = df["conference"].astype(str).str.strip()

    # Normalize team names
    df["team"] = df["team"].replace(
        {
            "Ohio St.": "Ohio State",
            "Michigan St.": "Michigan State",
            "Iowa St.": "Iowa State",
            "N.C. State": "NC State",
            "Miami FL": "Miami (FL)",
            "San Jose St.": "San Jose State",
            "Utah St.": "Utah State",
            "Kansas St.": "Kansas State",
            "Oklahoma St.": "Oklahoma State",
            "Tarleton St.": "Tarleton State",
            "Jackson St.": "Jackson State",
            "Mississippi St.": "Mississippi State",
            "Saint Mary's": "Saint Mary's",
            "St. John's": "St. John's",
        }
    )

    # These are whole-number percentages in the raw file and should become decimals
    pct_cols_divide_100 = [
        "min_pct",
        "usg",
        "efg_pct",
        "ts_pct",
        "orb_rate",
        "drb_rate",
        "ast_rate",
        "tov_rate",
        "blk_rate",
        "stl_rate",
        "ftr",
        "twop_pct",
    ]

    for col in pct_cols_divide_100:
        if col in df.columns:
            df[col] = df[col] / 100.0

    # 3P% is already scraped like .391, so leave it alone unless it came in as 39.1
    if "threep_pct" in df.columns:
        df["threep_pct"] = df["threep_pct"].apply(
            lambda x: x / 100.0 if pd.notna(x) and x > 1 else x
        )

    return df


def main():
    input_path = "data/raw/torvik_raw.txt"
    output_path = "data/external/torvik_clean.csv"

    df = clean_torvik_raw(input_path)

    print("\nPreview:")
    print(df.head())

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nShape:", df.shape)

    df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()