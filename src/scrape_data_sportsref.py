import time
from io import StringIO
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup


BASE_URL = "https://www.sports-reference.com"
SEASON_URL = "https://www.sports-reference.com/cbb/seasons/men/2026-school-stats.html"


def fetch_page(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=20)

    if response.status_code != 200:
        raise Exception(f"Failed to fetch {url}: {response.status_code}")

    return response.text


def get_team_urls(season_url: str) -> pd.DataFrame:
    html = fetch_page(season_url)
    soup = BeautifulSoup(html, "html.parser")

    table = soup.find("table", id="basic_school_stats")
    if table is None:
        raise ValueError("Could not find table with id 'basic_school_stats'")

    rows = table.find("tbody").find_all("tr")
    team_data = []

    for row in rows:
        if "class" in row.attrs and "thead" in row["class"]:
            continue

        school_cell = row.find("td", {"data-stat": "school_name"})
        if school_cell is None:
            continue

        link = school_cell.find("a")
        if link is None:
            continue

        team_name = link.text.strip()
        team_url = urljoin(BASE_URL, link["href"])

        team_data.append({
            "team": team_name,
            "team_url": team_url
        })

    return pd.DataFrame(team_data)


def scrape_advanced_stats_table(team_name: str, team_url: str) -> pd.DataFrame:
    html = fetch_page(team_url)
    tables = pd.read_html(StringIO(html))

    # Based on your UCLA test, table 11 is the advanced player stats table
    advanced_stats = tables[11].copy()
    advanced_stats["team"] = team_name
    advanced_stats["team_url"] = team_url

    return advanced_stats


if __name__ == "__main__":
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    teams_df = get_team_urls(SEASON_URL)

    all_dfs = []
    failed_teams = []

    for i, row in teams_df.iterrows():
        team_name = row["team"]
        team_url = row["team_url"]

        try:
            df = scrape_advanced_stats_table(team_name, team_url)
            all_dfs.append(df)
            print(f"[{i + 1}/{len(teams_df)}] Success: {team_name}")
            time.sleep(2)
        except Exception as e:
            failed_teams.append({
                "team": team_name,
                "team_url": team_url,
                "error": str(e)
            })
            print(f"[{i + 1}/{len(teams_df)}] Failed: {team_name} -> {e}")
            time.sleep(2)

    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        combined_df.to_csv(output_dir / "all_teams_advanced_stats_2026.csv", index=False)
        print("\nSaved combined stats to data/raw/all_teams_advanced_stats_2026.csv")
        print("Combined shape:", combined_df.shape)

    if failed_teams:
        failed_df = pd.DataFrame(failed_teams)
        failed_df.to_csv(output_dir / "failed_teams_2026.csv", index=False)
        print("\nSaved failed teams to data/raw/failed_teams_2026.csv")
        print("Number of failed teams:", len(failed_df))
    else:
        print("\nNo failed teams.")