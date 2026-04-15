"""
dashboard/app.py — PIR Basketball Model — Streamlit dashboard

Run from the repo root:
    streamlit run dashboard/app.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PIR — Player Impact Rating",
    page_icon="🏀",
    layout="wide",
)

ROOT = Path(__file__).parent.parent
FULL_BOARD_PATH    = ROOT / "data/processed/AIO_v6_full_board.csv"
PORTAL_PATH        = ROOT / "data/processed/portal_targets.csv"
SLEEPERS_PATH      = ROOT / "data/processed/portal_sleepers.csv"

TEAL  = "#0f766e"
BLUE  = "#1d4ed8"
SLATE = "#94a3b8"
DARK  = "#0f172a"

# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------

@st.cache_data
def load_full_board() -> pd.DataFrame:
    df = pd.read_csv(FULL_BOARD_PATH)
    # Friendly display rounding
    for col in ["pir", "pir_pct", "bpr", "bpm", "ts_pct", "offense_score_raw", "defense_score"]:
        if col in df.columns:
            df[col] = df[col].round(3)
    return df


@st.cache_data
def load_portal_targets() -> pd.DataFrame:
    if not PORTAL_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(PORTAL_PATH)
    for col in ["pir", "bpr", "bpm", "rank_gap"]:
        if col in df.columns:
            df[col] = df[col].round(3)
    return df


@st.cache_data
def load_portal_sleepers() -> pd.DataFrame:
    if not SLEEPERS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(SLEEPERS_PATH)
    for col in ["pir", "bpr", "bpm", "rank_gap"]:
        if col in df.columns:
            df[col] = df[col].round(3)
    return df


# ---------------------------------------------------------------------------
# Radar chart helper
# ---------------------------------------------------------------------------

RADAR_STATS = {
    "TS%":        "ts_pct",
    "Ball Sec.":  "tov_pct",       # inverted below
    "Playmaking": "ast_per_min",
    "Off. Reb.":  "orb_per_min",
    "Defense":    "defense_score",
    "BPR":        "bpr",
}


def _percentile_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Return 0-1 percentile rank of col across the full board."""
    return df[col].rank(pct=True, na_option="bottom")


@st.cache_data
def build_radar_percentiles(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-compute 0-1 percentile for every radar stat. Inverts tov_pct."""
    out = df[["player", "team"]].copy()
    for label, col in RADAR_STATS.items():
        if col not in df.columns:
            out[label] = np.nan
            continue
        pct = _percentile_series(df, col)
        out[label] = 1 - pct if col == "tov_pct" else pct   # lower TOV% = better
    return out


def radar_chart(players_pct: pd.DataFrame, player_names: list[str]) -> plt.Figure:
    """Draw a polar radar chart for the selected players."""
    labels = list(RADAR_STATS.keys())
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]   # close the loop

    colors = [TEAL, BLUE, "#7c3aed", "#b45309"]
    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"polar": True})

    for i, name in enumerate(player_names):
        row = players_pct[players_pct["player"] == name]
        if row.empty:
            continue
        vals = row[labels].values.flatten().tolist()
        vals += vals[:1]
        ax.plot(angles, vals, color=colors[i % len(colors)], linewidth=2, label=name)
        ax.fill(angles, vals, color=colors[i % len(colors)], alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25th", "50th", "75th", "100th"], fontsize=7, color="grey")
    ax.spines["polar"].set_visible(False)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9, frameon=False)
    fig.patch.set_facecolor("white")
    return fig


# ---------------------------------------------------------------------------
# Shared sidebar filters
# ---------------------------------------------------------------------------

def _confidence_filter(df: pd.DataFrame, key: str) -> pd.DataFrame:
    tiers = st.sidebar.multiselect(
        "Confidence tier", ["High", "Medium", "Low"],
        default=["High", "Medium"], key=key,
    )
    if tiers:
        df = df[df["confidence"].isin(tiers)]
    return df


def _min_mp_filter(df: pd.DataFrame, key: str) -> pd.DataFrame:
    min_mp = st.sidebar.slider("Min minutes played", 600, 1300, 700, step=50, key=key)
    return df[df["mp"] >= min_mp]


# ---------------------------------------------------------------------------
# Tab 1 — Full Board
# ---------------------------------------------------------------------------

def tab_full_board(df: pd.DataFrame) -> None:
    st.header("Full Player Board")

    # ── sidebar filters ──────────────────────────────────────────────────────
    st.sidebar.subheader("Full Board filters")
    df = _confidence_filter(df, "fb_conf")
    df = _min_mp_filter(df, "fb_mp")

    pos_opts = sorted(df["pos"].dropna().unique().tolist())
    sel_pos  = st.sidebar.multiselect("Position", pos_opts, default=pos_opts, key="fb_pos")
    if sel_pos:
        df = df[df["pos"].isin(sel_pos)]

    search = st.sidebar.text_input("Search player name", key="fb_search").strip().lower()
    if search:
        df = df[df["player"].str.lower().str.contains(search, na=False)]

    # ── summary metrics ──────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Players shown", len(df))
    col2.metric("High confidence", int((df["confidence"] == "High").sum()))
    col3.metric("BPR coverage", f"{df['bpr'].notna().mean()*100:.0f}%")
    col4.metric("BPM coverage", f"{df['bpm'].notna().mean()*100:.0f}%")

    # ── table ────────────────────────────────────────────────────────────────
    display_cols = [c for c in [
        "rank", "player", "team", "pos", "mp", "confidence",
        "pir", "pir_pct", "offense_score_raw", "defense_score",
        "bpr", "bpm", "ts_pct",
    ] if c in df.columns]

    st.dataframe(
        df[display_cols].reset_index(drop=True),
        use_container_width=True,
        height=600,
        column_config={
            "pir":      st.column_config.NumberColumn("PIR",      format="%.3f"),
            "pir_pct":  st.column_config.NumberColumn("PIR pct",  format="%.1f"),
            "bpr":      st.column_config.NumberColumn("BPR",      format="%.2f"),
            "bpm":      st.column_config.NumberColumn("BPM",      format="%.1f"),
            "ts_pct":   st.column_config.NumberColumn("TS%",      format="%.3f"),
            "offense_score_raw": st.column_config.NumberColumn("Off. Score", format="%.3f"),
            "defense_score":     st.column_config.NumberColumn("Def. Score", format="%.3f"),
            "confidence": st.column_config.TextColumn("Conf."),
        },
    )


# ---------------------------------------------------------------------------
# Tab 2 — Transfer Portal
# ---------------------------------------------------------------------------

def tab_transfer_portal(portal: pd.DataFrame, sleepers: pd.DataFrame) -> None:
    st.header("Transfer Portal")

    if portal.empty:
        st.warning("portal_targets.csv not found — run main.py first.")
        return

    # ── sidebar filters ──────────────────────────────────────────────────────
    st.sidebar.subheader("Portal filters")
    min_mp = st.sidebar.slider("Min minutes played", 600, 1300, 700, step=50, key="pt_mp")
    portal = portal[portal["mp"] >= min_mp]

    conf_opts = ["High", "Medium", "Low"]
    sel_conf  = st.sidebar.multiselect("Confidence tier", conf_opts,
                                       default=["High", "Medium"], key="pt_conf")
    if sel_conf:
        portal = portal[portal["confidence"].isin(sel_conf)]

    search = st.sidebar.text_input("Search player name", key="pt_search").strip().lower()
    if search:
        player_col = "player" if "player" in portal.columns else "player_x"
        portal = portal[portal[player_col].str.lower().str.contains(search, na=False)]

    # ── summary ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transfer players", len(portal))
    c2.metric("Sleepers flagged", int(portal["is_sleeper"].sum()) if "is_sleeper" in portal.columns else "—")
    c3.metric("BPR coverage", f"{portal['bpr'].notna().mean()*100:.0f}%")
    c4.metric("Median rank gap", f"{portal['rank_gap'].median():.1f}" if "rank_gap" in portal.columns else "—")

    # ── main targets table ────────────────────────────────────────────────────
    st.subheader("All Transfer Targets (sorted by PIR)")
    player_col = "player" if "player" in portal.columns else "player_x"
    disp = [c for c in [
        "transfer_rank", player_col, "previous_school", "destination",
        "pir", "rank", "confidence", "bpr", "bpr_rank_in_portal",
        "rank_gap", "bpm", "mp", "match_type",
    ] if c in portal.columns]
    st.dataframe(
        portal[disp].reset_index(drop=True),
        use_container_width=True,
        height=480,
        column_config={
            "transfer_rank":     st.column_config.NumberColumn("# Portal",  format="%d"),
            "rank":              st.column_config.NumberColumn("# Full Bd", format="%d"),
            "pir":               st.column_config.NumberColumn("PIR",       format="%.3f"),
            "bpr":               st.column_config.NumberColumn("BPR",       format="%.2f"),
            "bpr_rank_in_portal":st.column_config.NumberColumn("BPR rank",  format="%d"),
            "rank_gap":          st.column_config.NumberColumn("Rank gap",  format="%d",
                                     help="+N = model rates N spots higher than BPR does"),
        },
    )

    # ── sleepers ─────────────────────────────────────────────────────────────
    st.subheader("🔍 Sleepers — model materially outranks BPR consensus")
    if sleepers.empty:
        st.info("No sleepers found with current filters.")
    else:
        st.dataframe(
            sleepers[[c for c in disp if c in sleepers.columns]].reset_index(drop=True),
            use_container_width=True,
            height=320,
        )


# ---------------------------------------------------------------------------
# Tab 3 — Player Comparison (radar)
# ---------------------------------------------------------------------------

def tab_player_comparison(df: pd.DataFrame) -> None:
    st.header("Player Comparison")

    radar_pct = build_radar_percentiles(df)
    all_players = sorted(df["player"].dropna().unique().tolist())

    st.sidebar.subheader("Select players to compare")
    defaults = all_players[:2] if len(all_players) >= 2 else all_players
    selected = st.sidebar.multiselect(
        "Players (up to 4)", all_players, default=defaults, max_selections=4,
        key="cmp_players",
    )

    if not selected:
        st.info("Select at least one player in the sidebar.")
        return

    # ── stat card row ─────────────────────────────────────────────────────────
    stat_display = ["player", "team", "pos", "mp", "confidence",
                    "pir", "bpr", "bpm", "ts_pct", "offense_score_raw", "defense_score"]
    stat_cols = [c for c in stat_display if c in df.columns]
    card_df = df[df["player"].isin(selected)][stat_cols].drop_duplicates("player")

    st.dataframe(card_df.reset_index(drop=True), use_container_width=True,
                 column_config={
                     "pir": st.column_config.NumberColumn("PIR", format="%.3f"),
                     "bpr": st.column_config.NumberColumn("BPR", format="%.2f"),
                     "bpm": st.column_config.NumberColumn("BPM", format="%.1f"),
                     "ts_pct": st.column_config.NumberColumn("TS%", format="%.3f"),
                 })

    # ── radar ─────────────────────────────────────────────────────────────────
    st.subheader("Radar — percentile rank across all players")
    st.caption(
        "Each axis = percentile rank (0 = bottom, 1 = top) relative to all players "
        "with ≥ 600 minutes.  'Ball Sec.' inverts tov_pct so higher = fewer turnovers."
    )

    fig = radar_chart(radar_pct, selected)
    # centre the chart without stretching it
    _, mid, _ = st.columns([1, 3, 1])
    mid.pyplot(fig, use_container_width=True)

    # ── raw stat table ────────────────────────────────────────────────────────
    with st.expander("Raw values used in radar"):
        raw_cols = ["player", "team"] + [c for c in RADAR_STATS.values() if c in df.columns]
        st.dataframe(
            df[df["player"].isin(selected)][raw_cols].drop_duplicates("player").reset_index(drop=True),
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.title("🏀 PIR — Player Impact Rating")
    st.caption(
        "Ridge-predicted offensive score (target: Torvik prpg) · "
        "Position-adjusted defensive composite · "
        "EvanMiya BPR · Torvik BPM"
    )

    full_board     = load_full_board()
    portal_targets = load_portal_targets()
    portal_sleepers = load_portal_sleepers()

    tab1, tab2, tab3 = st.tabs(["Full Board", "Transfer Portal", "Player Comparison"])

    with tab1:
        tab_full_board(full_board)

    with tab2:
        tab_transfer_portal(portal_targets, portal_sleepers)

    with tab3:
        tab_player_comparison(full_board)


if __name__ == "__main__":
    main()
