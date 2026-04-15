import pandas as pd

from src.clean_data import clean_player_stats
from src.composite import compute_portal_rankings
from src.feature_engineering import create_offensive_features, create_defensive_features
from src.model_offense import fit_offensive_model
from src.model_defense import fit_defensive_model
from src.pir_utils import compute_pir, validate_model_outputs


# ---------------------------------------------------------------------------
# Conference metadata (kept for reference / future use)
# ---------------------------------------------------------------------------

CONF_STRENGTH = {
    "Big Ten":       25.7,
    "Big 12":        24.2,
    "SEC":           23.6,
    "Big East":      20.3,
    "ACC":           20.2,
    "Mountain West": 13.6,
    "WCC":           13.4,
    "Atlantic 10":   11.1,
    "American":       8.6,
    "Southland":      2.2,
}

TEAM_TO_CONF = {
    "Duke": "ACC",
    "Purdue": "Big Ten",
    "Michigan": "Big Ten",
    "Michigan State": "Big Ten",
    "Ohio State": "Big Ten",
    "Texas Tech": "Big 12",
    "NC State": "ACC",
    "Georgia": "SEC",
    "Indiana": "Big Ten",
    "Alabama": "SEC",
    "Houston": "Big 12",
    "Santa Clara": "WCC",
    "UCLA": "Big Ten",
    "Connecticut": "Big East",
    "St. John's": "Big East",
    "Florida": "SEC",
    "Arizona": "Big 12",
    "BYU": "Big 12",
    "Illinois": "Big Ten",
    "Iowa State": "Big 12",
    "Tennessee": "SEC",
    "North Carolina": "ACC",
    "Kansas": "Big 12",
    "Vanderbilt": "SEC",
    "Wisconsin": "Big Ten",
    "Nebraska": "Big Ten",
    "Louisville": "ACC",
    "Kentucky": "SEC",
    "Arkansas": "SEC",
    "Gonzaga": "WCC",
    "Saint Mary's": "WCC",
    "San Diego State": "Mountain West",
    "Utah State": "Mountain West",
    "Colorado State": "Mountain West",
    "Memphis": "American",
    "SMU": "ACC",
    "Miami (FL)": "ACC",
    "Miami (Fla.)": "ACC",
    "Auburn": "SEC",
    "Missouri": "SEC",
    "Oklahoma": "SEC",
    "Oklahoma State": "Big 12",
    "West Virginia": "Big 12",
    "Baylor": "Big 12",
    "Rutgers": "Big Ten",
    "Wake Forest": "ACC",
    "USC": "Big Ten",
    "Saint Louis": "Atlantic 10",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_name(name: str) -> str:
    if pd.isna(name):
        return ""
    name = str(name).strip().lower()
    for old, new in {".": "", ",": "", "'": "", "-": " "}.items():
        name = name.replace(old, new)
    name = " ".join(name.split())
    for suffix in [" jr", " sr", " ii", " iii", " iv", " v"]:
        if name.endswith(suffix):
            name = name[: -len(suffix)].strip()
    return name


def normalize_team(team: str) -> str:
    if pd.isna(team):
        return ""
    team = str(team).strip()
    replacements = {
        "Miami (Fla.)":         "Miami (FL)",
        "Miami FL":             "Miami (FL)",
        "Ohio St.":             "Ohio State",
        "Ohio St":              "Ohio State",
        "Michigan St.":         "Michigan State",
        "Michigan St":          "Michigan State",
        "Iowa St.":             "Iowa State",
        "Iowa St":              "Iowa State",
        "N.C. State":           "NC State",
        "NC St.":               "NC State",
        "Mississippi St.":      "Mississippi State",
        "Utah St.":             "Utah State",
        "San Jose St.":         "San Jose State",
        "Kansas St.":           "Kansas State",
        "Oklahoma St.":         "Oklahoma State",
        "Tarleton St.":         "Tarleton State",
        "Jackson St.":          "Jackson State",
        "Bethune Cookman":      "Bethune-Cookman",
        "Saint Mary's":         "Saint Mary's",
        "Loyola (MD)":          "Loyola Maryland",
        "Loyola Md.":           "Loyola Maryland",
        "Arizona St.":          "Arizona State",
        "Arizona St":           "Arizona State",
        "Ole Miss":             "Mississippi",
        "UIC":                  "Illinois-Chicago",
        "St. Bonaventure":      "Saint Bonaventure",
        "St. Joseph's":         "Saint Joseph's",
        "St. John's":           "St. John's",
        "FGCU":                 "Florida Gulf Coast",
        "Southern Miss":        "Southern Mississippi",
        "Southern Miss.":       "Southern Mississippi",
        "UNC-Greensboro":       "UNC Greensboro",
        "USC Upstate":          "South Carolina Upstate",
        "Northwestern St.":     "Northwestern State",
        "Northwestern St":      "Northwestern State",
        "VCU":                  "VCU",
        "Gardner\u2013Webb":    "Gardner-Webb",
        "ETSU":                 "East Tennessee State",
        "IU Indy":              "IU Indianapolis",
        "Mercyhurst":           "Mercyhurst",
        "UNCG":                 "UNC Greensboro",
    }
    return replacements.get(team, team)


def zscore(series: pd.Series) -> pd.Series:
    return (series - series.mean()) / series.std()


def merge_bpr_with_fallback(merged: pd.DataFrame, bpr_df: pd.DataFrame) -> pd.DataFrame:
    """Exact match on (player_clean, team_clean); fall back to best row per player."""
    merged = merged.merge(
        bpr_df[["player_clean", "team_clean", "bpr", "obpr", "dbpr", "plus_minus"]],
        on=["player_clean", "team_clean"],
        how="left",
    )

    missing_mask = merged["bpr"].isna()
    if missing_mask.sum() == 0:
        return merged

    best_bpr = (
        bpr_df.sort_values("bpr", ascending=False)
        .drop_duplicates("player_clean")
    )
    fallback = merged.loc[missing_mask, ["player_clean"]].merge(
        best_bpr[["player_clean", "bpr", "obpr", "dbpr", "plus_minus"]],
        on="player_clean",
        how="left",
    )
    merged.loc[missing_mask, ["bpr", "obpr", "dbpr", "plus_minus"]] = (
        fallback[["bpr", "obpr", "dbpr", "plus_minus"]].values
    )
    return merged


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # =====================================================================
    # LOAD + CLEAN
    # =====================================================================
    df = pd.read_csv("data/raw/all_teams_advanced_stats_2026.csv")
    df = clean_player_stats(df)
    df = create_offensive_features(df)
    df = create_defensive_features(df)

    # =====================================================================
    # CLEAN MATCH KEYS + CONFERENCE
    # =====================================================================
    df["team"]         = df["team"].apply(normalize_team)
    df["player_clean"] = df["player"].apply(normalize_name)
    df["team_clean"]   = df["team"].apply(normalize_team)

    df["conference"]    = df["team"].map(TEAM_TO_CONF)
    df["conf_strength"] = df["conference"].map(CONF_STRENGTH)
    df["conf_strength"] = df["conf_strength"].fillna(df["conf_strength"].mean())

    # =====================================================================
    # TORVIK — merge early so prpg is available as the offensive target
    # =====================================================================
    torvik_df = pd.read_csv("data/external/torvik_clean.csv")
    torvik_df["player_clean"] = torvik_df["player"].apply(normalize_name)
    torvik_df["team_clean"]   = torvik_df["team"].apply(normalize_team)

    df = df.merge(
        torvik_df[["player_clean", "team_clean", "prpg", "bpm", "ortg", "usg",
                   "ts_pct", "ast_rate", "tov_rate"]],
        on=["player_clean", "team_clean"],
        how="left",
        suffixes=("", "_torvik"),
    )

    # =====================================================================
    # OFFENSIVE MODEL — RidgeCV + out-of-fold predictions (target: prpg)
    # =====================================================================
    _, df, _, _ = fit_offensive_model(df)

    # =====================================================================
    # DEFENSIVE SCORE — position-adjusted box-score composite (no DRTG)
    # =====================================================================
    df = fit_defensive_model(df)

    # =====================================================================
    # EVANMIYA BPR
    # =====================================================================
    bpr_df = pd.read_csv("data/external/evanmiya_bpr.csv")
    bpr_df["player_clean"] = bpr_df["player"].apply(normalize_name)
    bpr_df["team_clean"]   = bpr_df["team"].apply(normalize_team)

    df = merge_bpr_with_fallback(df, bpr_df)

    print("\nMATCH COVERAGE:")
    print(f"  Sports-Reference rows: {len(df)}")
    print(f"  EvanMiya BPR matches:  {df['bpr'].notna().sum()}")
    print(f"  Torvik BPM matches:    {df['bpm'].notna().sum()}")

    # =====================================================================
    # PIR COMPOSITE  (Problems 1–4 all fixed inside compute_pir / models)
    # =====================================================================
    merged = compute_pir(df)

    # =====================================================================
    # VALIDATION
    # =====================================================================
    validate_model_outputs(merged)

    # =====================================================================
    # DISAGREEMENT METRICS  (for scouting / hidden gems)
    # =====================================================================
    bpr_z         = zscore(merged["bpr"])
    torvik_bpm_z  = zscore(merged["bpm"])
    merged["vs_bpr_disagreement"]    = merged["pir"] - bpr_z
    merged["vs_torvik_disagreement"] = merged["pir"] - torvik_bpm_z

    hidden_gems = merged[
        (merged["mp"] >= 700)
        & (merged["bpr"].notna())
        & (merged["bpr"] >= 1.5)
    ].copy()

    print("TOP 20 YOUR MODEL > BPR (FILTERED HIDDEN GEMS):\n")
    print(
        hidden_gems.sort_values("vs_bpr_disagreement", ascending=False)[
            ["player", "team", "vs_bpr_disagreement", "pir", "bpr", "bpm", "mp"]
        ].head(20)
    )

    # =====================================================================
    # TRANSFER PORTAL — match, then tag is_transfer on the full board
    # =====================================================================
    portal_df = pd.read_csv("data/external/verbal_commits_transfers_clean.csv")
    portal_df["player_clean"]          = portal_df["player"].apply(normalize_name)
    portal_df["previous_school_clean"] = portal_df["previous_school"].apply(normalize_team)

    stat_cols = [c for c in [
        "player", "team", "player_clean", "team_clean",
        "pir", "rank", "pir_pct", "confidence",
        "bpr", "bpm", "mp",
        "vs_bpr_disagreement", "vs_torvik_disagreement",
    ] if c in merged.columns]

    # Step 1: exact match on (player, previous school)
    exact_matches = portal_df.merge(
        merged[stat_cols],
        left_on=["player_clean", "previous_school_clean"],
        right_on=["player_clean", "team_clean"],
        how="left",
    )
    exact_matches["match_type"] = exact_matches["pir"].apply(
        lambda x: "exact" if pd.notna(x) else ""
    )

    # Step 2: player-only fallback (unique player names only)
    unmatched           = exact_matches[exact_matches["pir"].isna()].copy()
    unique_player_board = merged.groupby("player_clean").filter(lambda x: len(x) == 1).copy()

    drop_from_unmatched = [
        c for c in stat_cols + ["match_type"]
        if c in unmatched.columns and c != "player_clean"
    ]
    fallback_matches = unmatched.drop(columns=drop_from_unmatched, errors="ignore").merge(
        unique_player_board[stat_cols],
        on="player_clean",
        how="left",
    )
    fallback_matches["match_type"] = fallback_matches["pir"].apply(
        lambda x: "player_only" if pd.notna(x) else ""
    )

    portal_merged = pd.concat(
        [exact_matches[exact_matches["pir"].notna()],
         fallback_matches[fallback_matches["pir"].notna()],
         fallback_matches[fallback_matches["pir"].isna()]],
        ignore_index=True, sort=False,
    )

    print("\nTRANSFER MATCH COVERAGE:")
    print(f"  Portal rows:          {len(portal_df)}")
    print(f"  Exact matches:        {(portal_merged['match_type'] == 'exact').sum()}")
    print(f"  Player-only matches:  {(portal_merged['match_type'] == 'player_only').sum()}")
    print(f"  Matched total:        {portal_merged['pir'].notna().sum()}")

    # ── Tag is_transfer + portal metadata on the full board ─────────────────
    # Use the matched set to back-fill previous_school / destination onto merged.
    portal_meta = (
        portal_merged[portal_merged["pir"].notna()]
        [["player_clean", "previous_school", "destination", "match_type"]]
        .drop_duplicates("player_clean")
    )
    merged = merged.merge(portal_meta, on="player_clean", how="left")
    merged["is_transfer"] = merged["previous_school"].notna()

    # =====================================================================
    # PORTAL RANKINGS — compute_portal_rankings() handles ranks + sleepers
    # =====================================================================
    compute_portal_rankings(merged)

    # =====================================================================
    # SAVE FULL BOARD
    # =====================================================================
    merged.to_csv("data/processed/AIO_v6_full_board.csv", index=False)
    print("\nSaved data/processed/AIO_v6_full_board.csv")


if __name__ == "__main__":
    main()
