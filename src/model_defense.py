import pandas as pd

from src.pir_utils import compute_defense_score


def fit_defensive_model(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the defensive score as a position-adjusted box-score composite.

    No regression is used here.  DRTG is almost entirely determined by team
    defensive scheme and the four teammates on the floor — regressing on it
    produces a team quality meter, not a player defensive rating.

    Instead, the score is a direct weighted sum of individually-attributable
    defensive statistics (steals, blocks, defensive rebounds, personal fouls),
    each z-scored within position groups so guards and bigs are compared to
    their own peers.

    Returns the input dataframe with 'defense_score' added.
    """
    df = df.copy()
    df["defense_score"] = compute_defense_score(df)
    return df
