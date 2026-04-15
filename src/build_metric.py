import pandas as pd


def compute_offensive_rating(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Normalize stats
    stats = ["efg_pct", "tov", "orb", "fta", "mp"]

    for stat in stats:
        df[f"{stat}_z"] = (df[stat] - df[stat].mean()) / df[stat].std()

    # Four Factors weights (adapted for player level)
    df["offense_score"] = (
        0.40 * df["efg_pct_z"] -   # shooting
        0.25 * df["tov_z"] +       # turnovers (penalty)
        0.20 * df["orb_z"] +       # rebounding
        0.15 * df["fta_z"]         # free throw pressure
    )

    # Minutes stabilization
    df["minutes_weight"] = df["mp"] / df["mp"].max()
    df["offense_score"] = df["offense_score"] * df["minutes_weight"]

    return df