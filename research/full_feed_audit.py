"""Reconstruct the two reform windows independently from NHL Gamecenter records."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import copysign, hypot
from pathlib import Path

import pandas as pd

from pilot.fetch import dl
from research.paper_analysis import CONTROLS, OUT, PRIMARY, REFORM, effect, levels, subgroup
from research.paper_audit import BARRIERS, STOP_REASON, situation
from research.shift_audit import PBP_URL


RESTART_KIND = {reason: kind for kind, reason in STOP_REASON.items()}
SHOT_ON_GOAL = {"shot-on-goal", "goal"}


def shot_outcome(plays, index, clock, attacker, *, terminal_shot=False):
    for i in range(index + 1, len(plays)):
        second, play = plays[i]
        if not 0 <= second - clock <= 10:
            break
        kind = play["typeDescKey"]
        details = play.get("details", {})
        if kind in SHOT_ON_GOAL and details.get("eventOwnerTeamId") == attacker:
            return 1
        if kind in BARRIERS or kind == "goal":
            if terminal_shot and kind == "stoppage" and details.get("reason") == STOP_REASON["freeze"]:
                # Some logs place the saved shot after its whistle at the same second.
                for following_second, following in plays[i + 1:i + 5]:
                    following_kind = following["typeDescKey"]
                    if following_second != second or following_kind in BARRIERS or following_kind == "goal":
                        break
                    if (following_kind == "shot-on-goal"
                            and following["details"]["eventOwnerTeamId"] == attacker):
                        return 1
            break
    return 0


def restart_kind(plays, index, clock, draw_x, roster, attacker, defender):
    """Return the eligible reason and whether the relevant records are adjacent."""
    # The matching window used in the audit allows up to 14 records before the draw.
    scanned = []
    for j in range(index - 1, max(index - 15, -1), -1):
        second, play = plays[j]
        if play["typeDescKey"] == "faceoff":
            break
        scanned.append((j, second, play))
    stop = next(((j, p) for j, second, p in scanned
                 if second == clock and p["typeDescKey"] == "stoppage"), None)
    if stop is None:
        return None, False
    stop_index, stoppage = stop
    details = stoppage.get("details", {})
    kind = RESTART_KIND.get(details.get("reason"))
    if details.get("secondaryReason") not in (None, "tv-timeout") or kind is None:
        return None, False
    if kind == "icing":
        return kind, stop_index == index - 1
    for j, second, play in scanned:
        d = play.get("details", {})
        x, y = d.get("xCoord"), d.get("yCoord")
        if not 0 <= clock - second <= 2 or x is None or x * draw_x <= 0:
            continue
        if (kind == "freeze" and play["typeDescKey"] == "shot-on-goal"
                and d.get("eventOwnerTeamId") == attacker and y is not None):
            # The season extract supplies distance rounded to a tenth of a foot.
            qualifies = 0 < round(hypot(copysign(89, draw_x) - x, y), 1) <= 40
        elif (kind == "netting" and play["typeDescKey"] == "blocked-shot"
              and roster.get(d.get("blockingPlayerId")) == defender
              and roster.get(d.get("shootingPlayerId")) == attacker):
            qualifies = abs(x) >= 30
        else:
            continue
        return (kind, stop_index == index - 1 and j == index - 2) if qualifies else (None, False)
    return None, False


def game_restarts(raw, *, elapsed_order):
    roster = {row["playerId"]: row["teamId"] for row in raw["rosterSpots"]}
    periods = defaultdict(list)
    for play in sorted(raw["plays"], key=lambda play: play["sortOrder"]):
        period, clock = situation(play)
        if period in (1, 2, 3):
            periods[period].append((clock, play))
    for period, plays in periods.items():
        if elapsed_order:
            plays.sort(key=lambda pair: pair[0])  # Stable sort preserves the recorded order within a second.
        for i, (clock, draw) in enumerate(plays):
            if draw["typeDescKey"] != "faceoff":
                continue
            d = draw.get("details", {})
            x, y = d.get("xCoord"), d.get("yCoord")
            if x is None or y is None or abs(abs(x) - 69) > 8 or abs(abs(y) - 22) > 8:
                continue
            winner, loser = d.get("winningPlayerId"), d.get("losingPlayerId")
            winning_team, losing_team = roster.get(winner), roster.get(loser)
            if (winning_team is None or losing_team is None or winning_team == losing_team
                    or d.get("eventOwnerTeamId") != winning_team or d.get("zoneCode") not in ("O", "D")):
                continue
            attacker, defender = ((winning_team, losing_team) if d["zoneCode"] == "O" else
                                  (losing_team, winning_team))
            five_on_five = draw.get("situationCode") == "1551"
            kind, adjacent = restart_kind(plays, i, clock, x, roster, attacker, defender)
            yield dict(
                game=raw["id"], year=raw["season"] % 10_000, month=int(raw["gameDate"][5:7]),
                period=period, stop_seconds=clock, winner=winner, loser=loser,
                kind=kind if five_on_five else None, adjacent=adjacent,
                left=int(x * y > 0), home_att=int(attacker == raw["homeTeam"]["id"]), five_on_five=five_on_five,
                shot=shot_outcome(plays, i, clock, attacker),
                terminal_shot=shot_outcome(plays, i, clock, attacker, terminal_shot=True) if elapsed_order else None,
            )


def read_game(game, cache):
    path = cache / f"{game}.json"
    archived = OUT / "audit" / path.name
    if not path.exists():
        if archived.exists():
            path = archived
        else:
            dl(PBP_URL.format(game=game), path)
    content = path.read_bytes()
    raw = json.loads(content)
    if raw["id"] != game or raw["gameType"] != 2 or raw["season"] % 10_000 not in REFORM:
        raise ValueError(f"Unexpected game in {path}")
    return sha256(content).hexdigest(), list(game_restarts(raw, elapsed_order=False)), list(game_restarts(raw, elapsed_order=True))


def matched_outcomes(sample, direct):
    keys = ["game", "period", "stop_seconds", "winner", "loser"]
    # Repeated faceoffs can share a key. Use the first in the displayed event order.
    merged = sample.merge(direct.drop_duplicates(keys), on=keys, how="left",
                          suffixes=("", "_direct"), indicator=True, validate="one_to_one")
    if not merged["_merge"].eq("both").all() or not merged.month.eq(merged.month_direct).all():
        raise ValueError("Some season-extract draws failed to match the official feed")
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=OUT / "full_feed_cache")
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    cards = pd.read_parquet(OUT / "restarts.parquet")
    cards = cards.loc[cards.year.isin(REFORM)].copy()
    games = sorted(cards.game.unique())
    sample = subgroup(cards.loc[~cards.suspect_period], ["icing", *CONTROLS]).copy()
    sample["winner"] = sample.draw_taker.where(sample.win.eq(1), sample.def_taker)
    sample["loser"] = sample.def_taker.where(sample.win.eq(1), sample.draw_taker)

    checksums, raw_rows, elapsed_rows = [], [], []
    with ThreadPoolExecutor(8) as pool:
        for game, (digest, raw, elapsed) in zip(games, pool.map(lambda game: read_game(game, args.cache_dir), games)):
            checksums.append({"game": game, "sha256": digest})
            raw_rows.extend(raw)
            elapsed_rows.extend(elapsed)
    raw = pd.DataFrame(raw_rows)
    elapsed = pd.DataFrame(elapsed_rows)
    raw_matched = matched_outcomes(sample, raw)
    elapsed_matched = matched_outcomes(sample, elapsed)
    eligible = elapsed.loc[elapsed.kind.notna()]

    specs = {
        "pinned extract": (sample, PRIMARY),
        "matched, raw event order": (raw_matched, "shot"),
        "matched, elapsed-time order": (elapsed_matched, "shot"),
        "matched, allow terminal saved shot": (elapsed_matched, "terminal_shot"),
        "reselected, adjacent records": (eligible.loc[eligible.adjacent], "terminal_shot"),
        "reselected, intervening records allowed": (eligible, "terminal_shot"),
    }
    estimates = []
    for spec, (draws, outcome) in specs.items():
        for control in CONTROLS:
            data = draws.loc[draws.kind.isin(["icing", control])]
            change, lo, hi = effect(levels(data, "icing", outcome), REFORM)
            estimates.append(dict(spec=spec, control=control, n=len(data), change=change, lo=lo, hi=hi))

    matches = elapsed_matched.assign(
        left_agrees=elapsed_matched.left.eq(elapsed_matched.left_direct),
        attacking_end_agrees=elapsed_matched.home_att.eq(elapsed_matched.home_att_direct),
        raw_outcome_agrees=raw_matched[PRIMARY].eq(raw_matched.shot),
        elapsed_outcome_agrees=elapsed_matched[PRIMARY].eq(elapsed_matched.shot),
        terminal_outcome_agrees=elapsed_matched[PRIMARY].eq(elapsed_matched.terminal_shot),
    )
    summary = matches.groupby(["year", "kind"]).agg(
        matched=("game", "size"), five_on_five=("five_on_five", "sum"), left_agrees=("left_agrees", "sum"),
        attacking_end_agrees=("attacking_end_agrees", "sum"), raw_outcome_agrees=("raw_outcome_agrees", "sum"),
        elapsed_outcome_agrees=("elapsed_outcome_agrees", "sum"),
        terminal_outcome_agrees=("terminal_outcome_agrees", "sum"),
    )
    pd.DataFrame(checksums).to_csv(OUT / "full_feed_checksums.csv", index=False)
    summary.to_csv(OUT / "full_feed_summary.csv")
    pd.DataFrame(estimates).to_csv(OUT / "full_feed_estimates.csv", index=False)
    print(f"Reconstructed {len(games):,} games and matched {len(matches):,} analysis draws")


if __name__ == "__main__":
    main()
