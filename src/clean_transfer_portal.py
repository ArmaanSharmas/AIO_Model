import re
from pathlib import Path
import pandas as pd


def normalize_name(name: str) -> str:
    if pd.isna(name):
        return ""

    name = str(name)
    name = name.replace("\xa0", " ")
    name = name.replace(".", "")
    name = name.replace(",", "")
    name = name.replace("'", "")
    name = name.replace("-", " ")
    name = re.sub(r"\s+", " ", name).strip().lower()

    suffixes = [" jr", " sr", " ii", " iii", " iv", " v"]
    for suffix in suffixes:
        if name.endswith(suffix):
            name = name[: -len(suffix)].strip()

    return name


def extract_player_name(raw: str) -> str:
    """
    Examples:
    Xavier AbreuwarningFreshman | Shooting Guard | ...
    Eric AckerwarningJunior | Point Guard | ...
    Henri AdiassaSenior | Center | ...

    We want only:
    Xavier Abreu
    Eric Acker
    Henri Adiassa
    """
    if pd.isna(raw):
        return ""

    raw = str(raw).replace("\xa0", " ").strip()

    # Hard stop at the first pipe
    raw = raw.split("|")[0].strip()

    # Insert a separator before class words if they are glued to the name
    raw = re.sub(r"(Freshman|Sophomore|Junior|Senior|Graduate|Grad)\b", r" \1", raw, flags=re.IGNORECASE)

    # Remove "warning" and anything after it
    raw = re.sub(r"warning.*$", "", raw, flags=re.IGNORECASE).strip()

    # Remove class words and anything after them
    raw = re.sub(r"\b(Freshman|Sophomore|Junior|Senior|Graduate|Grad)\b.*$", "", raw, flags=re.IGNORECASE).strip()

    # Remove trailing roster/measurements junk if any sneaks in
    raw = re.sub(r"\b(Point Guard|Shooting Guard|Combo Guard|Guard|Wing|Small Forward|Power Forward|Forward|Center)\b.*$", "", raw, flags=re.IGNORECASE).strip()

    # Keep only name-safe characters
    raw = re.sub(r"[^A-Za-z\s\.\'\-]", " ", raw)

    # Collapse whitespace
    raw = re.sub(r"\s+", " ", raw).strip()

    return raw


def normalize_team(team: str) -> str:
    if pd.isna(team):
        return ""

    team = str(team).replace("\xa0", " ").strip()
    team = re.sub(r"\s+", " ", team)

    replacements = {
        "Ohio St.": "Ohio State",
        "Ohio St": "Ohio State",
        "Michigan St.": "Michigan State",
        "Michigan St": "Michigan State",
        "Iowa St.": "Iowa State",
        "Iowa St": "Iowa State",
        "N.C. State": "NC State",
        "NC St.": "NC State",
        "Miami FL": "Miami (FL)",
        "Miami (Fla.)": "Miami (FL)",
        "San Jose St.": "San Jose State",
        "Utah St.": "Utah State",
        "Kansas St.": "Kansas State",
        "Oklahoma St.": "Oklahoma State",
        "Tarleton St.": "Tarleton State",
        "Jackson St.": "Jackson State",
        "Mississippi St.": "Mississippi State",
        "Saint Mary's": "Saint Mary's",
        "St. John's": "St. John's",
        "Loyola (MD)": "Loyola Maryland",
        "Loyola Md.": "Loyola Maryland",
        "Arizona St.": "Arizona State",
        "Arizona St": "Arizona State",
        "Ole Miss": "Mississippi",
        "UIC": "Illinois-Chicago",
        "St. Bonaventure": "Saint Bonaventure",
        "St. Joseph's": "Saint Joseph's",
        "Bethune Cookman": "Bethune-Cookman",
        "FGCU": "Florida Gulf Coast",
        "Southern Miss": "Southern Mississippi",
        "Southern Miss.": "Southern Mississippi",
        "UNC-Greensboro": "UNC Greensboro",
        "USC Upstate": "South Carolina Upstate",
        "Northwestern St.": "Northwestern State",
        "Northwestern St": "Northwestern State",
        "VCU": "VCU",
    }

    return replacements.get(team, team)


def main():
    input_path = "data/external/verbal_commits_transfers_raw.csv"
    output_path = "data/external/verbal_commits_transfers_clean.csv"

    df = pd.read_csv(input_path)

    df.columns = [str(col).strip().lower() for col in df.columns]

    rename_map = {
        "previous school": "previous_school",
        "date lock": "date",
    }
    df = df.rename(columns=rename_map)

    keep_cols = [col for col in ["date", "player", "previous_school", "destination"] if col in df.columns]
    df = df[keep_cols].copy()

    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    df = df.replace({"nan": "", "None": "", "<NA>": ""})

    df["player_raw"] = df["player"]
    df["player"] = df["player"].apply(extract_player_name)
    df["player_clean"] = df["player"].apply(normalize_name)

    if "previous_school" in df.columns:
        df["previous_school"] = df["previous_school"].apply(normalize_team)
        df["previous_school_clean"] = df["previous_school"].apply(normalize_team)
    else:
        df["previous_school"] = ""
        df["previous_school_clean"] = ""

    if "destination" in df.columns:
        df["destination"] = df["destination"].apply(normalize_team)
    else:
        df["destination"] = ""

    df = df[df["player_clean"] != ""].copy()
    df = df.drop_duplicates(subset=["player_clean", "previous_school_clean"]).reset_index(drop=True)

    print("\nPreview:")
    print(df[["player_raw", "player", "player_clean", "previous_school", "previous_school_clean"]].head(10))

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nShape:", df.shape)

    aio_path = Path("data/processed/AIO_v6_full_board.csv")
    if aio_path.exists():
        aio = pd.read_csv(aio_path)
        aio["player_clean"] = aio["player"].apply(normalize_name)
        aio["team_clean"] = aio["team"].apply(normalize_team)

        exact_overlap = df.merge(
            aio[["player_clean", "team_clean"]],
            left_on=["player_clean", "previous_school_clean"],
            right_on=["player_clean", "team_clean"],
            how="inner",
        )

        player_only_overlap = df.merge(
            aio[["player_clean"]].drop_duplicates(),
            on="player_clean",
            how="inner",
        )

        print("\nOVERLAP DIAGNOSTIC VS AIO_v6_full_board:")
        print(f"Exact player+school overlaps: {len(exact_overlap)}")
        print(f"Player-only overlaps: {len(player_only_overlap)}")

        print("\nSample exact overlaps:")
        print(exact_overlap[["player_clean", "previous_school_clean"]].head(10))

        print("\nSample player-only overlaps:")
        print(player_only_overlap[["player", "previous_school", "player_clean", "previous_school_clean"]].head(10))

    df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()