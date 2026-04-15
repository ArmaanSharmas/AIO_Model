from io import StringIO
from pathlib import Path
import time
import re

import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By


def build_driver() -> webdriver.Chrome:
    options = Options()
    options.add_argument("--start-maximized")
    options.add_argument("--disable-blink-features=AutomationControlled")
    return webdriver.Chrome(options=options)


def normalize_col(col) -> str:
    col = str(col).strip().lower()
    col = col.replace("\n", " ")
    col = re.sub(r"\s+", " ", col)
    return col


def score_table(df: pd.DataFrame) -> float:
    cols = [normalize_col(c) for c in df.columns]
    score = 0

    keywords = [
        "date",
        "lock",
        "player",
        "name",
        "previous school",
        "school",
        "destination",
        "to",
        "from",
        "status",
    ]

    for kw in keywords:
        if any(kw in c for c in cols):
            score += 1

    score += min(len(df), 1000) / 100.0
    score += min(len(df.columns), 20) / 10.0
    return score


def choose_best_visible_table(driver: webdriver.Chrome) -> pd.DataFrame | None:
    """
    Read the currently visible HTML tables from the rendered DOM, not page_source.
    This is much more reliable for JS-paginated tables.
    """
    tables = driver.find_elements(By.TAG_NAME, "table")
    candidates = []

    for idx, table in enumerate(tables):
        try:
            if not table.is_displayed():
                continue

            outer_html = table.get_attribute("outerHTML")
            parsed_tables = pd.read_html(StringIO(outer_html))
            for parsed in parsed_tables:
                candidates.append((score_table(parsed), idx, parsed))
        except Exception:
            continue

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][2]


def clean_transfer_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            " ".join([str(x) for x in tup if str(x) != "nan"]).strip()
            for tup in df.columns
        ]

    df.columns = [normalize_col(c) for c in df.columns]
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")

    if len(df.columns) > 0:
        first_col = df.columns[0]
        df = df[df[first_col].astype(str).str.lower() != first_col.lower()]

    rename_map = {}
    for col in df.columns:
        if col in {"player", "name", "player name"}:
            rename_map[col] = "player"
        elif col in {"previous school", "from", "school"}:
            rename_map[col] = "previous school"
        elif col in {"destination", "to", "new school"}:
            rename_map[col] = "destination"
        elif col in {"date", "date lock", "date/lock", "lock"}:
            rename_map[col] = "date lock"

    df = df.rename(columns=rename_map)

    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    df = df.replace({"nan": "", "None": "", "<NA>": ""})

    return df


def get_page_signature(df: pd.DataFrame) -> tuple:
    if df is None or df.empty:
        return ("empty", 0)

    cols = tuple(df.columns.tolist())

    player_col = None
    for c in df.columns:
        if normalize_col(c) == "player":
            player_col = c
            break

    if player_col is not None:
        first_vals = tuple(df[player_col].astype(str).head(15).tolist())
    else:
        first_vals = tuple(df.iloc[:15, 0].astype(str).tolist())

    return (cols, first_vals, len(df))


def scrape_verbal_commits_transfers_manual(max_pages: int = 10) -> pd.DataFrame:
    driver = build_driver()
    all_pages = []
    seen_signatures = set()

    try:
        driver.get("https://www.verbalcommits.com/")

        print("\nIMPORTANT:")
        print("1. In the browser, go to the Verbal Commits transfer list page.")
        print("2. Set rows-per-page to the largest value if possible.")
        print("3. For each page, manually navigate in the browser first.")
        print("4. Then come back here and press ENTER to capture that visible page.")
        print("5. Type 'done' when there are no more pages.\n")

        for page_num in range(1, max_pages + 1):
            cmd = input(f"Page {page_num}: press ENTER to capture, or type 'done' to finish: ").strip().lower()
            if cmd == "done":
                break

            # Give the browser a second to finish rendering
            time.sleep(1.5)

            best_table = choose_best_visible_table(driver)
            if best_table is None:
                print(f"No visible table found on page {page_num}.")
                continue

            cleaned = clean_transfer_table(best_table)
            sig = get_page_signature(cleaned)

            if sig in seen_signatures:
                print(f"Page {page_num} still matches a previously captured page. Make sure the browser truly changed pages before pressing ENTER.")
                continue

            seen_signatures.add(sig)
            all_pages.append(cleaned)

            total_rows = sum(len(x) for x in all_pages)
            print(f"Captured page {page_num}: shape={cleaned.shape} | total rows so far={total_rows}")

        if not all_pages:
            return pd.DataFrame()

        combined = pd.concat(all_pages, ignore_index=True)

        subset = [c for c in ["date lock", "player", "previous school", "destination"] if c in combined.columns]
        if subset:
            combined = combined.drop_duplicates(subset=subset)
        else:
            combined = combined.drop_duplicates()

        return combined.reset_index(drop=True)

    finally:
        driver.quit()


def main():
    output_dir = Path("data/external")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = scrape_verbal_commits_transfers_manual(max_pages=10)

    print("\nPreview:")
    print(df.head())

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nShape:", df.shape)

    output_path = output_dir / "verbal_commits_transfers_raw.csv"
    df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()