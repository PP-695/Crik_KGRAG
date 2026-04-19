"""Parse Cricsheet IPL JSON into match-level CSV aggregates.

The graph stores match-level aggregates rather than delivery nodes so it remains
small enough for Neo4j AuraDB Free.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

RAW_DIR = Path(__file__).parent / "raw" / "matches"
PROCESSED_DIR = Path(__file__).parent / "processed"

BOWLER_WICKET_KINDS = {
    "bowled",
    "caught",
    "caught and bowled",
    "hit wicket",
    "lbw",
    "stumped",
}


def _first_date(info: dict[str, Any]) -> str:
    dates = info.get("dates") or ["unknown"]
    return str(dates[0])


def _season(info: dict[str, Any], date_str: str) -> str:
    season = info.get("season")
    if isinstance(season, list):
        return str(season[0])
    if season:
        return str(season)
    return date_str[:4] if date_str != "unknown" else "unknown"


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Skipping {path.name}: {exc}")
        return None


def parse_all() -> None:
    PROCESSED_DIR.mkdir(exist_ok=True)
    json_files = sorted(RAW_DIR.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError("No JSON files found. Run data/download_cricsheet.py first.")

    matches: list[dict[str, Any]] = []
    players: dict[str, dict[str, Any]] = {}
    batting_rows: list[dict[str, Any]] = []
    bowling_rows: list[dict[str, Any]] = []

    for json_file in tqdm(json_files, desc="Parsing matches"):
        data = _load_json(json_file)
        if not data:
            continue

        info = data.get("info", {})
        teams = info.get("teams", [])
        if len(teams) != 2:
            continue

        team1, team2 = teams
        date_str = _first_date(info)
        season = _season(info, date_str)
        venue = info.get("venue") or "Unknown"
        city = info.get("city") or venue
        outcome = info.get("outcome", {})
        by = outcome.get("by", {})
        winner = outcome.get("winner") or ""

        matches.append(
            {
                "match_id": json_file.stem,
                "date": date_str,
                "season": season,
                "venue": venue,
                "city": city,
                "team1": team1,
                "team2": team2,
                "winner": winner,
                "result": outcome.get("result", "normal" if winner else "no_result"),
                "margin_runs": by.get("runs", 0),
                "margin_wickets": by.get("wickets", 0),
                "toss_winner": info.get("toss", {}).get("winner", ""),
                "toss_decision": info.get("toss", {}).get("decision", ""),
            }
        )

        registry = info.get("registry", {}).get("people", {})
        for team in teams:
            for player_name in info.get("players", {}).get(team, []):
                player_id = registry.get(player_name, player_name)
                row = players.setdefault(
                    player_name,
                    {
                        "player_id": player_id,
                        "name": player_name,
                        "teams": set(),
                        "seasons": set(),
                    },
                )
                row["teams"].add(team)
                row["seasons"].add(season)

        batting = defaultdict(
            lambda: {"runs": 0, "balls": 0, "fours": 0, "sixes": 0, "team": ""}
        )
        bowling = defaultdict(
            lambda: {"balls": 0, "runs": 0, "wickets": 0, "team": ""}
        )

        for innings in data.get("innings", []):
            batting_team = innings.get("team", "")
            fielding_team = team1 if batting_team == team2 else team2

            for over in innings.get("overs", []):
                for delivery in over.get("deliveries", []):
                    runs = delivery.get("runs", {})
                    extras = delivery.get("extras", {})
                    batter = delivery.get("batter", "")
                    bowler = delivery.get("bowler", "")
                    batter_runs = int(runs.get("batter", 0) or 0)
                    total_runs = int(runs.get("total", 0) or 0)
                    wide = int(extras.get("wides", 0) or 0) > 0
                    no_ball = int(extras.get("noballs", 0) or 0) > 0
                    legal_ball = not wide and not no_ball

                    if batter:
                        bat = batting[batter]
                        bat["team"] = batting_team
                        bat["runs"] += batter_runs
                        if legal_ball:
                            bat["balls"] += 1
                        if batter_runs == 4:
                            bat["fours"] += 1
                        elif batter_runs == 6:
                            bat["sixes"] += 1

                    if bowler:
                        bowl = bowling[bowler]
                        bowl["team"] = fielding_team
                        if legal_ball:
                            bowl["balls"] += 1
                        non_bowler_extras = (
                            int(extras.get("byes", 0) or 0)
                            + int(extras.get("legbyes", 0) or 0)
                            + int(extras.get("penalty", 0) or 0)
                        )
                        bowl["runs"] += max(total_runs - non_bowler_extras, 0)
                        for wicket in delivery.get("wickets", []) or []:
                            if wicket.get("kind") in BOWLER_WICKET_KINDS:
                                bowl["wickets"] += 1

        for player_name, stats in batting.items():
            balls = int(stats["balls"])
            batting_rows.append(
                {
                    "match_id": json_file.stem,
                    "player": player_name,
                    "team": stats["team"],
                    "runs": stats["runs"],
                    "balls": balls,
                    "fours": stats["fours"],
                    "sixes": stats["sixes"],
                    "strike_rate": round(stats["runs"] / balls * 100, 2)
                    if balls
                    else 0.0,
                }
            )

        for player_name, stats in bowling.items():
            balls = int(stats["balls"])
            overs = balls // 6 + (balls % 6) / 10
            bowling_rows.append(
                {
                    "match_id": json_file.stem,
                    "player": player_name,
                    "team": stats["team"],
                    "overs": round(overs, 1),
                    "balls": balls,
                    "runs_conceded": stats["runs"],
                    "wickets": stats["wickets"],
                    "economy": round(stats["runs"] / (balls / 6), 2) if balls else 0.0,
                }
            )

    player_rows = [
        {
            "name": row["name"],
            "player_id": row["player_id"],
            "teams": "|".join(sorted(row["teams"])),
            "seasons": "|".join(sorted(row["seasons"])),
        }
        for row in players.values()
    ]

    random.seed(42)
    player_names = [row["name"] for row in player_rows]
    selections: list[dict[str, Any]] = []
    if player_names:
        for user_id in range(1, 51):
            picks = random.sample(player_names, min(20, len(player_names)))
            for day, player_name in enumerate(picks, start=1):
                selections.append(
                    {
                        "user_id": f"user_{user_id:03d}",
                        "player": player_name,
                        "match_day": day,
                        "points_scored": random.randint(20, 150),
                    }
                )

    pd.DataFrame(matches).to_csv(PROCESSED_DIR / "matches.csv", index=False)
    pd.DataFrame(player_rows).to_csv(PROCESSED_DIR / "players.csv", index=False)
    pd.DataFrame(batting_rows).to_csv(PROCESSED_DIR / "batting.csv", index=False)
    pd.DataFrame(bowling_rows).to_csv(PROCESSED_DIR / "bowling.csv", index=False)
    pd.DataFrame(selections).to_csv(PROCESSED_DIR / "selections.csv", index=False)

    print(f"Matches: {len(matches)}")
    print(f"Players: {len(player_rows)}")
    print(f"Batting records: {len(batting_rows)}")
    print(f"Bowling records: {len(bowling_rows)}")
    print(f"Synthetic picks: {len(selections)}")


if __name__ == "__main__":
    parse_all()
