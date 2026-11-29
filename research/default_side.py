"""Check draw side after logged long misses immediately preceding an icing."""

import argparse
import json
from pathlib import Path

import pandas as pd

from pilot.secondary.policy import extract
from research.baseline import ROOT, local_pbp


def logged_clears(path, year):
    restarts, _ = extract(path, year, include_event_keys=True)
    icings = restarts.loc[restarts.icing.eq(1)]
    columns = ["game_id", "event_idx", "period", "period_seconds", "event_type", "event_team_type", "x", "y"]
    plays = pd.read_parquet(path, columns=columns).sort_values(["game_id", "event_idx"])
    draw = plays.loc[plays.event_type.eq("FACEOFF"), ["game_id", "event_idx", "x", "y"]].rename(columns={
        "game_id": "game", "event_idx": "draw_event_idx", "x": "draw_x", "y": "draw_y",
    })
    previous = plays[columns].shift().add_prefix("previous_")
    stops = plays[["game_id", "event_idx", "period_seconds"]].rename(columns={
        "game_id": "game", "event_idx": "stop_event_idx", "period_seconds": "whistle",
    })
    shot_details = stops.join(previous).loc[plays.event_type.eq("STOP") & previous.previous_event_type.eq("MISSED_SHOT")]
    candidates = icings.merge(shot_details, on=["game", "stop_event_idx"], validate="one_to_one")
    candidates = candidates.merge(draw, on=["game", "draw_event_idx"], validate="one_to_one")
    defending = candidates.home_att.map({0: "home", 1: "away"})
    observed = candidates.loc[
        candidates.previous_game_id.eq(candidates.game)
        & candidates.previous_period.eq(candidates.period)
        & candidates.previous_event_team_type.eq(defending)
        & candidates.whistle.sub(candidates.previous_period_seconds).between(0, 4)
        & candidates.previous_x.mul(candidates.draw_x).gt(0)
        & candidates.previous_y.abs().gt(0)
    ].copy()
    observed["same_side"] = observed.previous_y.mul(observed.draw_y).gt(0)
    return observed[["year", "game", "period", "whistle", "stop_event_idx", "draw_event_idx",
                     "previous_event_idx", "previous_period_seconds", "previous_x", "previous_y",
                     "draw_x", "draw_y", "same_side"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-cache", type=Path, help="Local directory with pilot Parquet files")
    args = parser.parse_args()
    sources = json.loads((ROOT / "pilot" / "sources.json").read_text())
    cases = pd.concat([
        logged_clears(local_pbp(source, args.seed_cache), source["year"])
        for source in sources if 2014 <= source["year"] <= 2020
    ], ignore_index=True)
    path = ROOT / "data" / "default-side-check.csv"
    cases.to_csv(path, index=False)
    print(cases.assign(after_rule=cases.year.ge(2020)).groupby("after_rule").same_side.agg(["size", "sum"]))
    print(path)


if __name__ == "__main__":
    main()
