"""
composite.py — portal ranking layer built on top of the full PIR board.

The full board (AIO_v6_full_board.csv) must already have:
  - pir, rank, bpr, bpm, mp, confidence  (from compute_pir)
  - is_transfer (bool)                    (flagged in main.py)
  - previous_school, destination          (joined from portal CSV in main.py)

compute_portal_rankings() adds four derived columns:
  transfer_rank       — PIR rank within the transfer subset only
  bpr_rank_in_portal  — BPR rank within the same transfer subset
  rank_gap            — bpr_rank_in_portal minus transfer_rank
                        positive = model rates the player higher than BPR does
  is_sleeper          — True when the model materially outranks BPR consensus
                        and the player's raw BPR is below the portal median
                        (i.e. they aren't already a consensus pick)
"""

from pathlib import Path

import pandas as pd


PORTAL_TARGETS_PATH  = "data/processed/portal_targets.csv"
PORTAL_SLEEPERS_PATH = "data/processed/portal_sleepers.csv"

# Minimum minutes to appear in output rankings
MIN_MP = 700

# Rank-gap threshold for sleeper designation
SLEEPER_RANK_GAP = 10


def compute_portal_rankings(
    df: pd.DataFrame,
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Derive transfer-specific rankings from the full board.

    Parameters
    ----------
    df :
        The full PIR board with ``is_transfer`` and ``pir`` columns.
        Rows where ``is_transfer`` is False (or NaN) are filtered out.
    save :
        If True, write portal_targets.csv and portal_sleepers.csv to disk.

    Returns
    -------
    portal_targets : pd.DataFrame
        All matched transfer players sorted by PIR, with the four new columns.
    portal_sleepers : pd.DataFrame
        Subset of portal_targets where ``is_sleeper`` is True,
        sorted by rank_gap descending.
    """
    # ── 1. Filter to transfers with enough minutes and a valid PIR ──────────
    portal = (
        df[df["is_transfer"].fillna(False) & df["pir"].notna() & (df["mp"] >= MIN_MP)]
        .copy()
    )
    portal = portal.sort_values("pir", ascending=False).reset_index(drop=True)

    # ── 2. Transfer rank (PIR-based) ────────────────────────────────────────
    portal["transfer_rank"] = portal.index + 1

    # ── 3. BPR rank within the same portal subset ────────────────────────────
    # Players missing BPR land at the bottom (na_option="bottom").
    portal["bpr_rank_in_portal"] = (
        portal["bpr"]
        .rank(ascending=False, method="min", na_option="bottom")
        .astype(int)
    )

    # ── 4. Rank gap ──────────────────────────────────────────────────────────
    # Positive = model loves them more than BPR does.
    portal["rank_gap"] = portal["bpr_rank_in_portal"] - portal["transfer_rank"]

    # ── 5. Sleeper flag ──────────────────────────────────────────────────────
    bpr_median = portal["bpr"].median()
    portal["is_sleeper"] = (
        (portal["rank_gap"] >= SLEEPER_RANK_GAP)
        & portal["bpr"].notna()
        & (portal["bpr"] < bpr_median)
    )

    portal_targets  = portal.copy()
    portal_sleepers = (
        portal[portal["is_sleeper"]]
        .sort_values("rank_gap", ascending=False)
        .reset_index(drop=True)
        .copy()
    )

    # ── 6. Reporting ─────────────────────────────────────────────────────────
    print(f"\n[Portal Rankings]")
    print(f"  Transfer players (mp \u2265 {MIN_MP}, pir not null): {len(portal_targets)}")
    print(f"  BPR median in portal:  {bpr_median:.2f}")
    print(f"  Sleepers (rank_gap \u2265 {SLEEPER_RANK_GAP}, bpr < median): {len(portal_sleepers)}")

    print(f"\nTop 10 Transfer Targets:")
    cols = [c for c in ["transfer_rank", "player", "previous_school", "destination",
                        "pir", "bpr", "bpm", "confidence", "rank_gap"] if c in portal.columns]
    print(portal_targets[cols].head(10).to_string(index=False))

    print(f"\nTop 10 Sleepers (model \u003e\u003e BPR):")
    print(portal_sleepers[cols].head(10).to_string(index=False))

    # ── 7. Save ───────────────────────────────────────────────────────────────
    if save:
        Path(PORTAL_TARGETS_PATH).parent.mkdir(parents=True, exist_ok=True)
        portal_targets.to_csv(PORTAL_TARGETS_PATH, index=False)
        portal_sleepers.to_csv(PORTAL_SLEEPERS_PATH, index=False)
        print(f"\nSaved {PORTAL_TARGETS_PATH}")
        print(f"Saved {PORTAL_SLEEPERS_PATH}")

    return portal_targets, portal_sleepers
