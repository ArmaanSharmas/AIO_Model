import numpy as np
import pandas as pd


def create_offensive_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["fga_safe"] = df["fga"].replace(0, np.nan)

    # Scoring possessions denominator (used for tov_pct)
    df["scoring_possessions_proxy"] = df["fga"] + 0.44 * df["fta"] + df["tov"]
    df["scoring_possessions_proxy"] = df["scoring_possessions_proxy"].replace(0, np.nan)

    # True shooting %
    df["ts_pct"] = df["pts"] / (2 * (df["fga"] + 0.44 * df["fta"]))
    df["ts_pct"] = df["ts_pct"].replace([np.inf, -np.inf], np.nan)

    # Shot-profile / aggressiveness rates
    df["ftr"]      = df["fta"]    / df["fga_safe"]
    df["threepar"] = df["threepa"] / df["fga_safe"]

    # Turnover rate
    df["tov_pct"] = df["tov"] / df["scoring_possessions_proxy"]

    # Per-minute playmaking/creation (used in offensive model)
    mp_safe = df["mp"].replace(0, np.nan)
    df["ast_per_min"] = df["ast"] / mp_safe
    df["orb_per_min"] = df["orb"] / mp_safe

    # Clean infinities
    for col in ["ftr", "threepar", "tov_pct", "ast_per_min", "orb_per_min"]:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    return df


def create_defensive_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    mp_safe = df["mp"].replace(0, np.nan)

    df["stl_per_min"] = df["stl"] / mp_safe
    df["blk_per_min"] = df["blk"] / mp_safe
    df["drb_per_min"] = df["drb"] / mp_safe
    df["pf_per_min"]  = df["pf"]  / mp_safe

    for col in ["stl_per_min", "blk_per_min", "drb_per_min", "pf_per_min"]:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    return df
