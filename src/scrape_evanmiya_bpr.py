from pathlib import Path
import time
import pandas as pd

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By


URL = "https://evanmiya.com/?player_ratings"


def main():
    output_dir = Path("data/external")
    output_dir.mkdir(parents=True, exist_ok=True)

    options = Options()
    options.add_argument("--start-maximized")

    driver = webdriver.Chrome(options=options)

    try:
        driver.get(URL)

        print("\nIMPORTANT:")
        print("1. Log in if needed")
        print("2. Make sure you can SEE the player ratings table on the page")
        print("3. Scroll a little so the table is definitely rendered")
        input("Press ENTER once the full table is visible on screen... ")

        # give JS a little time
        time.sleep(3)

        # save page source for debugging if needed
        page_source_path = output_dir / "evanmiya_rendered_page.html"
        page_source_path.write_text(driver.page_source, encoding="utf-8")
        print(f"Saved rendered page source to: {page_source_path}")

        # Try pandas first on the fully rendered DOM
        tables = pd.read_html(driver.page_source)
        print(f"Found {len(tables)} tables in rendered page.")

        target_df = None

        for i, table in enumerate(tables):
            cols = [str(c).strip() for c in table.columns]
            cols_lower = [c.lower() for c in cols]

            # Look for a player ratings style table
            if (
                "bpr" in cols_lower
                or "obpr" in cols_lower
                or "dbpr" in cols_lower
                or "player" in cols_lower
            ):
                print(f"\nCandidate table {i}:")
                print(cols)
                target_df = table.copy()
                break

        if target_df is None:
            print("\nCould not find a ratings table via pandas.read_html().")
            print("This usually means the table is rendered in a JS widget that pandas cannot parse.")
            print("Next fallback is manual copy/paste from the visible table.")
            return

        output_path = output_dir / "evanmiya_player_ratings_raw.csv"
        target_df.to_csv(output_path, index=False)

        print(f"\nSaved table to: {output_path}")
        print("\nColumns:")
        print(target_df.columns.tolist())
        print("\nHead:")
        print(target_df.head())

    finally:
        driver.quit()


if __name__ == "__main__":
    main()