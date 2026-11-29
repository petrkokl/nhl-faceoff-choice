"""Cross-check the paper's restart labels and outcome against official game feeds."""

from concurrent.futures import ThreadPoolExecutor
import json

import pandas as pd

from pilot.fetch import dl
from research.paper_analysis import CONTROLS, OUT, PRIMARY, REFORM, effect, levels, subgroup
from research.shift_audit import PBP_URL, seconds


GAME_NUMBERS = (1, 41, 80, 117, 151, 191, 241, 281, 301, 351, 401, 451, 491, 551, 601, 631, 659, 701, 751, 801)
GAMES = [year * 1_000_000 + 20_000 + game for year in (2017, 2018, 2019) for game in GAME_NUMBERS]
STOP_REASON = {"icing": "icing", "freeze": "goalie-stopped-after-sog", "netting": "puck-in-netting"}
BARRIERS = {"stoppage", "faceoff", "penalty", "period-start", "period-end", "game-end"}


def situation(event):
    return event["periodDescriptor"]["number"], seconds(event["timeInPeriod"])


def match_restart(plays, index, row, roster):
    draw = plays[index]
    details = draw["details"]
    attacking_id = roster.get(row.draw_taker)
    defending_id = roster.get(row.def_taker)
    if not attacking_id or not defending_id or attacking_id == defending_id:
        return {"roster_match": False}
    period, clock = situation(draw)
    expected_zone = "O" if row.win else "D"
    correct_orientation = details.get("zoneCode") == expected_zone
    stop = plays[index - 1]
    prior = plays[index - 2]
    reason = STOP_REASON[row.kind]
    reason_correct = stop.get("details", {}).get("reason") == reason and situation(stop) == (period, clock)
    same_clock_reason = any(play["typeDescKey"] == "stoppage"
                           and play.get("details", {}).get("reason") == reason
                           and situation(play) == (period, clock) for play in plays)
    prior_checked, prior_in_window = None, None
    if row.kind in ("freeze", "netting"):
        def qualifies(play):
            preceding = play.get("details", {})
            prior_period, prior_clock = situation(play)
            raw_x = preceding.get("xCoord") or 0
            if prior_period != period or not 0 <= clock - prior_clock <= 2 or raw_x * details["xCoord"] <= 0:
                return False
            if row.kind == "netting":
                return (play["typeDescKey"] == "blocked-shot" and abs(raw_x) >= 30
                        and roster.get(preceding.get("blockingPlayerId")) == defending_id
                        and roster.get(preceding.get("shootingPlayerId")) == attacking_id)
            return play["typeDescKey"] == "shot-on-goal" and preceding.get("eventOwnerTeamId") == attacking_id

        prior_checked = qualifies(prior)
        prior_in_window = prior_checked or any(qualifies(play) for play in plays)

    shot = 0
    for play in plays[index + 1:]:
        following_period, following_clock = situation(play)
        if (following_period != period or not 0 <= following_clock - clock <= 10
            or play["typeDescKey"] in BARRIERS):
            break
        if (play["typeDescKey"] in ("shot-on-goal", "goal")
            and play.get("details", {}).get("eventOwnerTeamId") == attacking_id):
            shot = 1
            break
        if play["typeDescKey"] == "goal":
            break
    return dict(roster_match=True, direction_agrees=correct_orientation, raw_stop_prev=reason_correct,
                raw_stop_clock=same_clock_reason, raw_prior_qualifies=prior_checked,
                raw_prior_in_window=prior_in_window,
                shot_agrees=shot == getattr(row, PRIMARY), raw_faceoff_id=draw["eventId"])


def audit_game(item):
    game, data = item
    path = OUT / "audit" / f"{game}.json"
    if not path.exists():
        dl(PBP_URL.format(game=game), path)
    raw = json.loads(path.read_bytes())
    if raw["id"] != game:
        raise ValueError(f"Wrong game in {path}")
    roster = {row["playerId"]: row["teamId"] for row in raw["rosterSpots"]}
    plays = sorted(raw["plays"], key=lambda play: play["sortOrder"])
    index = {}
    for i, play in enumerate(plays):
        if play["typeDescKey"] == "faceoff":
            players = play.get("details", {})
            key = (*situation(play), players.get("winningPlayerId"), players.get("losingPlayerId"))
            index.setdefault(key, []).append(i)
    rows = []
    for row in data.itertuples(index=False):
        players = (row.draw_taker, row.def_taker) if row.win else (row.def_taker, row.draw_taker)
        matches = index.get((row.period, row.stop_seconds, *players), [])
        result = dict(year=row.year, game=game, period=row.period, stop_seconds=row.stop_seconds,
                      draw_event_idx=row.draw_event_idx, restart=row.kind, matched=len(matches) == 1)
        if len(matches) == 1:
            result.update(match_restart(plays, matches[0], row, roster))
        rows.append(result)
    return rows


def main():
    cards = pd.read_parquet(OUT / "restarts.parquet")
    eligible = cards.loc[cards.game.isin(GAMES) & ~cards.suspect_period
                         & (cards.kind.ne("freeze") | cards.shot_distance.le(40))]
    if eligible.game.nunique() != len(GAMES):
        raise ValueError("Some audit games lack an eligible restart")
    (OUT / "audit").mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        found = [row for game in pool.map(audit_game, eligible.groupby("game")) for row in game]
    audit = pd.DataFrame(found)
    audit.to_csv(OUT / "official_feed_audit.csv", index=False)
    totals = audit.groupby("restart").agg(
        draws=("matched", "size"), matched=("matched", "sum"),
        attacking_end_agrees=("direction_agrees", "sum"), same_clock_reason=("raw_stop_clock", "sum"),
        strict_stop_link=("raw_stop_prev", "sum"), prior_event_agrees=("raw_prior_qualifies", "sum"),
        prior_event_in_window=("raw_prior_in_window", "sum"),
        ten_second_outcome_agrees=("shot_agrees", "sum"),
    )
    totals.to_csv(OUT / "official_feed_summary.csv")
    discordant = audit.loc[audit.shot_agrees.eq(False), ["game", "draw_event_idx"]].assign(discordant=True)
    alternate = cards.loc[~cards.suspect_period].merge(
        discordant, on=["game", "draw_event_idx"], how="left", validate="one_to_one",
    )
    alternate[PRIMARY] = alternate[PRIMARY].where(alternate.discordant.ne(True), 1 - alternate[PRIMARY])
    estimates = []
    for control in CONTROLS:
        sample = subgroup(alternate, ["icing", control], REFORM)
        change, lo, hi = effect(levels(sample, "icing", PRIMARY), REFORM)
        estimates.append({"control": control, "change": change, "lo": lo, "hi": hi})
    pd.DataFrame(estimates).to_csv(OUT / "direct_feed_sensitivity.csv", index=False)
    print(totals.to_string())


if __name__ == "__main__":
    main()
