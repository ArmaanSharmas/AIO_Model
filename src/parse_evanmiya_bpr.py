from pathlib import Path
import pandas as pd
import re


RAW_FILE = "data/raw/evanmiya_raw.txt"
OUTPUT_FILE = "data/external/evanmiya_bpr.csv"


def clean_line(line: str) -> str:
    return str(line).replace("\xa0", " ").strip()


def is_int_string(s: str) -> bool:
    return bool(re.fullmatch(r"\d+", s))


def is_float_string(s: str) -> bool:
    return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", s))


def parse_blocks(lines: list[str]) -> list[dict]:
    """
    Expected EvanMiya raw block format per player:

    1
    Cameron Boozer
    Duke
    9.59
    4.85
    14.44
    2132
    9.96
    3.43
    13.39
    127.9
    86.0
    41.9
    629

    We only need:
    - player
    - team
    - obpr   (4th line)
    - dbpr   (5th line)
    - bpr    (6th line)
    - plus_minus (14th line)
    """
    rows = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]

        # each record starts with integer rank
        if not is_int_string(line):
            i += 1
            continue

        # need enough lines for a full record
        if i + 13 >= n:
            break

        rank = lines[i]
        player = lines[i + 1]
        team = lines[i + 2]
        obpr = lines[i + 3]
        dbpr = lines[i + 4]
        bpr = lines[i + 5]
        plus_minus = lines[i + 13]

        # validate numeric fields
        if (
            is_float_string(obpr)
            and is_float_string(dbpr)
            and is_float_string(bpr)
            and is_float_string(plus_minus)
        ):
            rows.append(
                {
                    "rank": int(rank),
                    "player": player,
                    "team": team,
                    "bpr": float(bpr),
                    "obpr": float(obpr),
                    "dbpr": float(dbpr),
                    "plus_minus": float(plus_minus),
                }
            )
            i += 14
        else:
            # if block does not validate, move forward one line and keep searching
            i += 1

    return rows


def main():
    raw_path = Path(RAW_FILE)
    out_path = Path(OUTPUT_FILE)

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw file not found: {RAW_FILE}")

    with open(raw_path, "r", encoding="utf-8") as f:
        lines = [clean_line(line) for line in f if clean_line(line)]

    print(f"Loaded {len(lines)} non-empty raw lines from {RAW_FILE}")

    rows = parse_blocks(lines)
    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError("No valid player rows were parsed from the raw file.")

    # drop duplicates just in case
    df = df.drop_duplicates(subset=["player", "team"]).reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print("\nPreview:")
    print(df.head(15))

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nShape:", df.shape)
    print(f"\nSaved rebuilt EvanMiya file to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()