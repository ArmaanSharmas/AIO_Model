"""
make_project_charts.py — regenerate all three static charts from processed CSVs.

Charts produced
---------------
1. top25_pir_bar_chart.png      — horizontal bar of top-25 players by PIR
2. offense_defense_quadrant.png — scatter of offense_score_raw_z vs defense_score_z
3. portal_dumbbell.png          — dumbbell comparing transfer_rank vs bpr_rank_in_portal
"""

from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FULL_BOARD_PATH   = "data/processed/AIO_v6_full_board.csv"
PORTAL_PATH       = "data/processed/portal_targets.csv"
OUTPUT_DIR        = Path("outputs/charts")

TEAL   = "#0f766e"
BLUE   = "#1d4ed8"
SLATE  = "#94a3b8"
DARK   = "#0f172a"
MUTED  = "#475569"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _wrap(text: str, width: int = 26) -> str:
    return "\n".join(textwrap.wrap(str(text), width))


def _clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_alpha(0.25)
    ax.spines["bottom"].set_alpha(0.25)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(axis="x", alpha=0.18, linewidth=0.8)


# ---------------------------------------------------------------------------
# Chart 1 — Top-25 PIR bar
# ---------------------------------------------------------------------------

def save_top25_bar_chart(df: pd.DataFrame, out: Path) -> None:
    chart_df = (
        df.dropna(subset=["pir"])
        .sort_values("pir", ascending=False)
        .head(25)
        .iloc[::-1]          # flip so #1 appears at the top
        .copy()
    )

    labels = [f"{r['player']}  ·  {r['team']}" for _, r in chart_df.iterrows()]
    values = chart_df["pir"].values

    # gradient palette: dark → teal → blue
    palette = [
        "#3730a3", "#4338ca", "#1d4ed8", "#0369a1", "#0284c7",
        "#0ea5e9", "#0891b2", "#0e7490", "#0f766e", "#0d9488",
        "#14b8a6", "#10b981", "#059669", "#16a34a", "#15803d",
        "#166534", "#1e3a5f", "#1e40af", "#1d4ed8", "#2563eb",
        "#3b82f6", "#60a5fa", "#7c3aed", "#6d28d9", "#5b21b6",
    ]
    colors = palette[-len(chart_df):]

    fig, ax = plt.subplots(figsize=(14, 10))
    bars = ax.barh(labels, values, color=colors, edgecolor="white", linewidth=0.8)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center", ha="left", fontsize=9.5, weight="bold", color=DARK,
        )

    ax.set_title("Top 25 Players — PIR (Player Impact Rating)", fontsize=20,
                 weight="bold", pad=16)
    ax.set_xlabel("PIR", fontsize=12)
    ax.text(0.0, 1.02,
            "Composite of Ridge-predicted offense, box-score defense, EvanMiya BPR, and Torvik BPM",
            transform=ax.transAxes, fontsize=10, color=MUTED)
    _clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out / "top25_pir_bar_chart.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved top25_pir_bar_chart.png")


# ---------------------------------------------------------------------------
# Chart 2 — Offense / Defense quadrant
# ---------------------------------------------------------------------------

def _interesting_points(df: pd.DataFrame) -> pd.DataFrame:
    """Players worth labelling: top PIR, extremes on each axis, outliers."""
    x, y = "offense_score_raw_z", "defense_score_z"
    sub = df.dropna(subset=[x, y, "pir"]).copy()
    cx, cy = sub[x].mean(), sub[y].mean()
    sub["dist"] = np.sqrt((sub[x] - cx) ** 2 + (sub[y] - cy) ** 2)
    return pd.concat([
        sub.nlargest(15, "pir"),
        sub.nlargest(8, x), sub.nsmallest(8, x),
        sub.nlargest(8, y), sub.nsmallest(8, y),
        sub.nlargest(12, "dist"),
    ]).drop_duplicates(subset=["player", "team"])


def save_offense_defense_quadrant(df: pd.DataFrame, out: Path) -> None:
    x_col, y_col = "offense_score_raw_z", "defense_score_z"
    chart_df = df.dropna(subset=[x_col, y_col]).copy()

    fig, ax = plt.subplots(figsize=(13, 9))

    ax.scatter(chart_df[x_col], chart_df[y_col],
               s=22, alpha=0.30, color=SLATE, edgecolors="none")

    hi = _interesting_points(chart_df)
    ax.scatter(hi[x_col], hi[y_col],
               s=60, alpha=0.95, color=TEAL, edgecolors="white",
               linewidths=0.6, zorder=3)

    x_mid, y_mid = chart_df[x_col].mean(), chart_df[y_col].mean()
    ax.axvline(x_mid, linestyle="--", linewidth=1.1, color=SLATE, alpha=0.9)
    ax.axhline(y_mid, linestyle="--", linewidth=1.1, color=SLATE, alpha=0.9)

    for _, row in hi.iterrows():
        ax.annotate(
            row["player"],
            (row[x_col], row[y_col]),
            xytext=(5, 5), textcoords="offset points",
            fontsize=8, color=DARK,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
        )

    for label, ha, va, x_frac, y_frac in [
        ("Two-Way Stars",  "right", "top",    0.98, 0.97),
        ("Defense-First",  "left",  "top",    0.02, 0.97),
        ("Offense-First",  "right", "bottom", 0.98, 0.03),
        ("Lower Impact",   "left",  "bottom", 0.02, 0.03),
    ]:
        ax.text(x_frac, y_frac, label, transform=ax.transAxes,
                ha=ha, va=va, fontsize=11, weight="bold", color=DARK)

    ax.set_title("Offense vs. Defense — Player Quadrant", fontsize=20,
                 weight="bold", pad=16)
    ax.set_xlabel("Offense Score (z)", fontsize=12)
    ax.set_ylabel("Defense Score (z)", fontsize=12)
    ax.text(0.0, 1.02,
            "x-axis = Ridge OOF prediction on prpg (position-adjusted). "
            "y-axis = steals/blocks/drb composite (position-adjusted).",
            transform=ax.transAxes, fontsize=10, color=MUTED)
    ax.grid(alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out / "offense_defense_quadrant.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved offense_defense_quadrant.png")


# ---------------------------------------------------------------------------
# Chart 3 — Portal dumbbell: transfer_rank vs bpr_rank_in_portal
# ---------------------------------------------------------------------------

def save_portal_dumbbell(portal_df: pd.DataFrame, out: Path) -> None:
    if portal_df.empty:
        print("  No portal data — skipping dumbbell chart.")
        return

    needed = {"transfer_rank", "bpr_rank_in_portal", "rank_gap"}
    if not needed.issubset(portal_df.columns):
        print(f"  Missing columns {needed - set(portal_df.columns)} — skipping dumbbell.")
        return

    chart = (
        portal_df.dropna(subset=["transfer_rank", "bpr_rank_in_portal"])
        .sort_values("transfer_rank")
        .head(25)
        .copy()
    )

    player_col = "player" if "player" in chart.columns else "player_x"
    school_col = "previous_school"

    fig, ax = plt.subplots(figsize=(16, 11))
    ys = np.arange(len(chart))

    labels = [
        _wrap(f"{r[player_col]}  ·  {r.get(school_col, '')}", 30)
        for _, r in chart.iterrows()
    ]

    # dumbbell connector
    for y, (_, row) in zip(ys, chart.iterrows()):
        ax.plot(
            [row["transfer_rank"], row["bpr_rank_in_portal"]],
            [y, y],
            color="#cbd5e1", linewidth=2.0, zorder=1,
        )

    ax.scatter(chart["transfer_rank"],      ys, s=90, color=TEAL, edgecolors="white",
               linewidths=0.8, label="Model rank", zorder=3)
    ax.scatter(chart["bpr_rank_in_portal"], ys, s=90, color=BLUE, edgecolors="white",
               linewidths=0.8, label="BPR rank",   zorder=3)

    # rank labels next to each dot
    for y, (_, row) in zip(ys, chart.iterrows()):
        ax.text(row["transfer_rank"]      - 0.3, y + 0.2,
                str(int(row["transfer_rank"])),      fontsize=8, color=TEAL, ha="right")
        ax.text(row["bpr_rank_in_portal"] + 0.3, y + 0.2,
                str(int(row["bpr_rank_in_portal"])), fontsize=8, color=BLUE)

    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 27)
    ax.set_xticks(range(1, 26))
    ax.set_xlabel("Rank within portal (lower = better)", fontsize=12)
    ax.set_title("Top 25 Transfer Targets: Model Rank vs. BPR Rank",
                 fontsize=19, weight="bold", pad=16)
    ax.text(0.0, 1.02,
            "Teal = PIR model rank.  Blue = EvanMiya BPR rank within the same portal set.  "
            "Longer line = larger disagreement.",
            transform=ax.transAxes, fontsize=10, color=MUTED)

    _clean_axes(ax)
    ax.grid(axis="x", alpha=0.18)
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    fig.subplots_adjust(left=0.38, right=0.97, top=0.92, bottom=0.07)
    plt.savefig(out / "portal_dumbbell.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved portal_dumbbell.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FULL_BOARD_PATH)

    portal_path = Path(PORTAL_PATH)
    portal_df   = pd.read_csv(portal_path) if portal_path.exists() else pd.DataFrame()

    print("Generating charts…")
    save_top25_bar_chart(df, OUTPUT_DIR)
    save_offense_defense_quadrant(df, OUTPUT_DIR)
    save_portal_dumbbell(portal_df, OUTPUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
