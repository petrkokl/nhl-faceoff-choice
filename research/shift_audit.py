"""Audit pre-whistle defending shifts in 12 games around the 2019 reform."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import groupby
import json
from math import hypot
from pathlib import Path
from statistics import mean

from pilot.fetch import dl


CACHE = Path(__file__).resolve().parents[1] / "data" / "shift-audit"
GAME_NUMBERS = (1, 151, 301, 451, 601, 751)
START_YEARS = (2018, 2019)
SHIFT_URL = "https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId%3D"
PBP_URL = "https://api-web.nhle.com/v1/gamecenter/{game}/play-by-play"
FREEZE = "goalie-stopped-after-sog"


def fetch_json(url, filename):
    path = CACHE / filename
    if not path.is_file():
        dl(url, path)
    return json.loads(path.read_bytes())


def seconds(clock):
    minutes, seconds = map(int, clock.split(":"))
    return 60 * minutes + seconds


def skater_shifts(chart, roster):
    intervals = defaultdict(set)
    for shift in chart:
        if shift["typeCode"] != 517 or not shift["startTime"] or not shift["endTime"]:
            continue
        start = seconds(shift["startTime"])
        end = seconds(shift["endTime"])
        player = shift["playerId"]
        spot = roster[player]
        if shift["teamId"] != spot["teamId"]:
            raise ValueError(f"Shift and roster team mismatch for {player}")
        if start < end and spot["positionCode"] != "G":
            intervals[(shift["period"], shift["teamId"])].add((player, start, end))
    return intervals


def linked_stoppages(plays, teams):
    for shot, stop, draw in zip(plays, plays[1:], plays[2:]):
        details = draw.get("details", {})
        stop_details = stop.get("details", {})
        reason = stop_details.get("reason")
        period = draw["periodDescriptor"]
        clock = draw["timeInPeriod"]
        zone = details.get("zoneCode")
        x, y = details.get("xCoord"), details.get("yCoord")
        if (
            stop["typeDescKey"] != "stoppage" or draw["typeDescKey"] != "faceoff"
            or reason not in ("icing", FREEZE)
            or stop_details.get("secondaryReason") not in (None, "tv-timeout")
            or period["periodType"] != "REG" or stop["periodDescriptor"] != period
            or stop["timeInPeriod"] != clock or zone not in ("O", "D")
            or stop.get("situationCode", shot.get("situationCode")) != "1551"
            or draw.get("situationCode") != "1551"
            or x is None or y is None or abs(abs(x) - 69) > 8 or abs(abs(y) - 22) > 8
        ):
            continue
        winner = details["eventOwnerTeamId"]
        opponent, = teams - {winner}
        defenders = opponent if zone == "O" else winner
        taker = details["losingPlayerId"] if zone == "O" else details["winningPlayerId"]
        if reason == FREEZE:
            saved = shot.get("details", {})
            shot_x, shot_y = saved.get("xCoord"), saved.get("yCoord")
            if (
                shot["typeDescKey"] != "shot-on-goal" or shot["periodDescriptor"] != period
                or not 0 <= seconds(clock) - seconds(shot["timeInPeriod"]) <= 2
                or saved.get("eventOwnerTeamId") != (winner if zone == "O" else opponent)
                or shot_x is None or shot_y is None
                or not 0 < hypot(shot_x - (89 if x > 0 else -89), shot_y) <= 40
            ):
                continue
        yield stop, draw, reason, defenders, taker


def audit_game(game):
    pbp = fetch_json(PBP_URL.format(game=game), f"{game}-pbp.json")
    charts = fetch_json(f"{SHIFT_URL}{game}", f"{game}-shifts.json")
    chart = charts["data"]
    if pbp["id"] != game or not chart or len(chart) != charts["total"]:
        raise ValueError(f"Incomplete or mismatched input for game {game}")
    if any(shift["gameId"] != game for shift in chart):
        raise ValueError(f"Mismatched shift game IDs for {game}")
    roster = {spot["playerId"]: spot for spot in pbp["rosterSpots"]}
    teams = {pbp["homeTeam"]["id"], pbp["awayTeam"]["id"]}
    intervals = skater_shifts(chart, roster)
    plays = sorted(pbp["plays"], key=lambda play: play["sortOrder"])
    rows = []
    for stop, draw, reason, defenders, taker in linked_stoppages(plays, teams):
        period = stop["periodDescriptor"]["number"]
        clock = stop["timeInPeriod"]
        t = seconds(clock)
        shifts = intervals[period, defenders]
        before = sorted((player, t - start) for player, start, end in shifts if start < t <= end)
        after = [player for player, start, end in shifts if start <= t < end]
        before_players = {player for player, _ in before}
        pre_five = len(before) == len(before_players) == 5
        post_five = len(after) == len(set(after)) == 5
        rows.append(dict(
            season_end=pbp["season"] % 10_000, game=game, date=pbp["gameDate"],
            period=period, clock=clock, stop_id=stop["eventId"], draw_id=draw["eventId"],
            reason=reason, defending_team=defenders, defending_taker=taker,
            pre_skaters=len(before_players), post_skaters=len(set(after)),
            pre_five=pre_five, post_five=post_five, taker_in_pre=taker in before_players,
            taker_in_post=taker in after,
            same_five=before_players == set(after) if pre_five and post_five else None,
            mean_age_seconds=mean(age for _, age in before) if pre_five else None,
            pre_players_and_ages=" ".join(f"{player}={age}" for player, age in before),
        ))
    return rows


def audit_rows():
    CACHE.mkdir(parents=True, exist_ok=True)
    games = [year * 1_000_000 + 20_000 + n for year in START_YEARS for n in GAME_NUMBERS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        return [row for game_rows in pool.map(audit_game, games) for row in game_rows]


def main():
    rows = audit_rows()
    if not rows:
        raise ValueError("No qualifying stoppages in audit games")
    path = CACHE / "defending_shifts.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def group(row):
        return row["season_end"], row["reason"]

    print(f"{len(START_YEARS) * len(GAME_NUMBERS)} games, {len(rows)} restarts")
    for (year, reason), group_rows in groupby(sorted(rows, key=group), key=group):
        sample = list(group_rows)
        pre_five = sum(row["pre_five"] for row in sample)
        both = [row for row in sample if row["same_five"] is not None]
        unchanged = sum(row["same_five"] for row in both)
        print(f"{year} {reason}: recovered pre-whistle five at {pre_five}/{len(sample)}; "
              f"same five at {unchanged}/{len(both)} with five on both sides of the whistle")
    print(path)


if __name__ == "__main__":
    main()
