import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Position groupings — used for within-group z-score normalization.
# Covers all position strings present in Sports-Reference data.
# ---------------------------------------------------------------------------
POSITION_GROUPS = {
    "Guard": ["PG", "SG", "G", "G-F"],
    "Wing":  ["SF", "SG-SF", "G-F", "F-G"],
    "Big":   ["PF", "C", "F-C", "C-F", "F"],
}


def position_adjusted_zscore(df: pd.DataFrame, col: str) -> pd.Series:
    """Z-score a column within each position group.

    Players whose position maps to multiple groups (e.g. "G-F" appears in
    both Guard and Wing) are assigned to the *first* matching group.
    Players with unknown/missing positions receive the population z-score.
    """
    result = pd.Series(np.nan, index=df.index)

    for group_name, positions in POSITION_GROUPS.items():
        # Only assign players not yet assigned (first-match wins)
        mask = df["pos"].isin(positions) & result.isna()
        group = df.loc[mask, col].dropna()
        if group.std() == 0 or len(group) < 10:
            continue
        result.loc[mask] = (df.loc[mask, col] - group.mean()) / group.std()

    # Fallback: population z-score for any still-unassigned rows
    still_nan = result.isna()
    if still_nan.any():
        col_data = df.loc[still_nan, col]
        global_mean = df[col].mean()
        global_std = df[col].std()
        if global_std > 0:
            result.loc[still_nan] = (col_data - global_mean) / global_std

    return result


# ---------------------------------------------------------------------------
# Confidence tiers based on minutes played
# ---------------------------------------------------------------------------

def assign_confidence(mp: float) -> str:
    if mp >= 900:
        return "High"
    elif mp >= 700:
        return "Medium"
    else:
        return "Low"


# ---------------------------------------------------------------------------
# Defensive score — direct weighted composite, no regression
# ---------------------------------------------------------------------------

DEFENSIVE_WEIGHTS = {
    "stl_per_min":  0.35,   # steals — most individually attributable
    "blk_per_min":  0.30,   # blocks — individually attributable
    "drb_per_min":  0.25,   # defensive rebounds — moderate team influence
    "pf_per_min":  -0.10,   # personal fouls — negative (more fouls = worse)
}


def compute_defense_score(df: pd.DataFrame) -> pd.Series:
    """Position-adjusted weighted composite of individual defensive box stats.

    NOTE: The defensive score is a box-score composite, not a regression-predicted value.
    Steals, blocks, and defensive rebounds are the most individually attributable
    defensive statistics available. This is intentionally conservative — claiming more
    precision than these stats support would be misleading. Shot quality, defensive
    positioning, and scheme fit are NOT captured here.
    """
    score = pd.Series(0.0, index=df.index)
    for col, weight in DEFENSIVE_WEIGHTS.items():
        if col not in df.columns:
            print(f"  WARNING: defensive feature '{col}' not found — skipping")
            continue
        z = position_adjusted_zscore(df, col)
        score += weight * z

    n_computed = (
        df[[c for c in DEFENSIVE_WEIGHTS if c in df.columns]]
        .notna()
        .all(axis=1)
        .sum()
    )
    print(f"\n[Defense Score]")
    print(
        "  NOTE: Box-score composite (steals, blocks, def. rebounds, fouls).\n"
        "  Shot quality, positioning, and scheme fit are NOT captured here."
    )
    print(f"  Computed for {n_computed} players")
    print(f"  Mean: {score.mean():.2f}, Std: {score.std():.2f}")

    return score.rename("defense_score")


# ---------------------------------------------------------------------------
# PIR composite
# ---------------------------------------------------------------------------

COMPOSITE_COMPONENTS = {
    "offense_score_raw": 0.30,  # OOF Ridge predictions (in ORTG units)
    "defense_score":     0.20,  # weighted box-score composite
    "bpr":               0.30,  # EvanMiya BPR
    "bpm":               0.20,  # Torvik BPM
}


def compute_pir(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the PIR composite rating.

    Steps:
    1. Z-score each component across all players.
    2. Weighted sum; players missing components are penalized by completeness ratio.
    3. Sqrt minutes stabilization so thin samples are down-weighted without
       completely burying high-efficiency players.
    4. Percentile rank and confidence tier added.
    """
    df = df.copy()

    # Z-score each component across the full population
    for col in COMPOSITE_COMPONENTS:
        col_data = df[col].dropna()
        if len(col_data) < 10 or col_data.std() == 0:
            df[f"{col}_z"] = np.nan
        else:
            df[f"{col}_z"] = (df[col] - col_data.mean()) / col_data.std()

    # Weighted sum (fill missing with 0 — penalized via completeness below)
    df["pir_raw"] = sum(
        weight * df[f"{col}_z"].fillna(0)
        for col, weight in COMPOSITE_COMPONENTS.items()
    )

    # Track how many of the four components each player has
    df["components_available"] = sum(
        df[col].notna().astype(int)
        for col in COMPOSITE_COMPONENTS
    )

    # Scale down players with missing components
    max_components = len(COMPOSITE_COMPONENTS)
    df["completeness"] = df["components_available"] / max_components
    df["pir_raw"] = df["pir_raw"] * df["completeness"]

    # Sqrt minutes stabilization (Problem 3 fix)
    df["pir"] = df["pir_raw"] * np.sqrt(df["mp"] / df["mp"].max())

    # Percentile rank 0–100
    df["pir_pct"] = df["pir"].rank(pct=True) * 100

    # Confidence tier
    df["confidence"] = df["mp"].apply(assign_confidence)

    # Coverage report
    full    = (df["components_available"] == max_components).sum()
    partial = ((df["components_available"] >= 2) & (df["components_available"] < max_components)).sum()
    sparse  = (df["components_available"] == 1).sum()

    print(f"\n[PIR Composite]")
    print(f"  Full data ({max_components}/{max_components} components): {full} players")
    print(f"  Partial data (2–{max_components - 1} components): {partial} players")
    print(f"  Sparse data (1 component): {sparse} players")

    df = df.sort_values("pir", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1

    return df


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_model_outputs(df: pd.DataFrame) -> None:
    """Post-fit sanity checks. Print warnings for anything suspicious."""
    print("\n=== MODEL VALIDATION ===")

    print(f"PIR mean: {df['pir'].mean():.3f}  (should be near 0)")
    print(f"PIR std:  {df['pir'].std():.3f}")
    print(f"PIR min:  {df['pir'].min():.3f}")
    print(f"PIR max:  {df['pir'].max():.3f}")

    print("\nTop 10 by PIR:")
    cols = [c for c in ["rank", "player", "team", "pir", "bpr", "bpm", "confidence"] if c in df.columns]
    print(df[cols].head(10).to_string(index=False))

    bad_conf = df[(df["confidence"] == "High") & (df["mp"] < 900)]
    if not bad_conf.empty:
        print(f"\nWARNING: {len(bad_conf)} 'High' confidence players have < 900 min")

    print("\nComponent coverage:")
    for col in ["offense_score_raw", "defense_score", "bpr", "bpm"]:
        if col in df.columns:
            pct = df[col].notna().mean() * 100
            print(f"  {col}: {pct:.1f}%")

    # Correlation sanity — PIR should track BPR and BPM closely
    corr_cols = [c for c in ["pir", "bpr", "bpm", "offense_score_raw"] if c in df.columns]
    if len(corr_cols) >= 3:
        corr = df[corr_cols].corr()
        if "bpr" in corr.columns:
            r = corr.loc["pir", "bpr"]
            flag = "" if r >= 0.5 else "  <-- WARNING: below 0.5"
            print(f"\nPIR vs BPR correlation: {r:.3f} (should be > 0.5){flag}")
        if "bpm" in corr.columns:
            r = corr.loc["pir", "bpm"]
            flag = "" if r >= 0.5 else "  <-- WARNING: below 0.5"
            print(f"PIR vs BPM correlation: {r:.3f} (should be > 0.5){flag}")

    if "is_transfer" in df.columns:
        n = df["is_transfer"].sum()
        print(f"\nTransfer players in master table: {n}")
        if n < 100:
            print("WARNING: fewer than 100 transfers matched — check fuzzy matching logs")

    print("=== END VALIDATION ===\n")
