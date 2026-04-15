import pandas as pd


def clean_player_stats(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Standardize column names
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace("%", "_pct", regex=False)
        .str.replace("3p", "threep", regex=False)
        .str.replace("2p", "twop", regex=False)
        .str.replace(" ", "_", regex=False)
    )

    # Drop columns we do not need right now
    drop_cols = [col for col in ["awards", "team_url"] if col in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # Convert numeric columns
    non_numeric = ["player", "pos", "team"]
    numeric_cols = [col for col in df.columns if col not in non_numeric]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove rows without a player name
    df = df.dropna(subset=["player"])
    df["player"] = df["player"].astype(str).str.strip()

    if "team" in df.columns:
        df["team"] = df["team"].astype(str).str.strip()

    if "pos" in df.columns:
        df["pos"] = df["pos"].astype(str).str.strip()

    # Stronger sample filter
    df = df[df["mp"] >= 600].copy()

    # Reset index
    df = df.reset_index(drop=True)

    return df