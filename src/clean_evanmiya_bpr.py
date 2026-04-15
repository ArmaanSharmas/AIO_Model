import pandas as pd


def clean_evanmiya_raw(file_path: str) -> pd.DataFrame:
    rows = []

    with open(file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    i = 0
    while i < len(lines):
        try:
            # Each player block starts with rank
            if lines[i].isdigit():
                player = lines[i + 1]
                team = lines[i + 2]

                obpr = float(lines[i + 3])
                dbpr = float(lines[i + 4])
                bpr = float(lines[i + 5])

                plus_minus = None
                try:
                    plus_minus = float(lines[i + 13])
                except Exception:
                    plus_minus = None

                rows.append(
                    {
                        "player": player,
                        "team": team,
                        "bpr": bpr,
                        "obpr": obpr,
                        "dbpr": dbpr,
                        "plus_minus": plus_minus,
                    }
                )

                # Move to next player block
                i += 14
            else:
                i += 1

        except Exception:
            i += 1

    df = pd.DataFrame(rows)

    # Basic cleanup
    if not df.empty:
        df["player"] = df["player"].astype(str).str.strip()
        df["team"] = df["team"].astype(str).str.strip()

    return df


def main():
    input_path = "data/raw/evanmiya_raw.txt"
    output_path = "data/external/evanmiya_bpr.csv"

    df = clean_evanmiya_raw(input_path)

    print("\nPreview:")
    print(df.head())

    print("\nShape:", df.shape)

    df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()