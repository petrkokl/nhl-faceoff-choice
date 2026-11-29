"""Generate the paper's estimates and robustness checks from the pinned NHL releases."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pilot.secondary.policy import extract
from research.baseline import ROOT, local_pbp
from research.shift_comparison import (
    YEARS as SHIFT_YEARS,
    adjusted_contrasts,
    attach_shifts,
    common_age_sample,
    local_shifts,
    read_shifts,
    restart_context,
)


OUT = ROOT / "data" / "paper"
YEARS = (*range(2014, 2021), 2023)
REFORM = (2019, 2020)
BEFORE = (2018, 2019)
PRIMARY = "att_sog10"
WINDOWS = ["att_sog5", PRIMARY, "att_sog15", "att_sog20"]
OUTCOMES = [*WINDOWS, "win", "net_unblocked20", "net_close_sog20", "att_goal20"]
CONTROLS = ["freeze", "netting"]
BIOS = ROOT / "pilot" / "validation" / "players.csv"
# NHL Winter Classic Guide, Table 1. Regular-season outdoor games in the analyzed windows.
OUTDOOR_GAMES = (
    2013020610, 2013020782, 2013020784, 2013020806, 2014020556, 2014020883,
    2015020565, 2015020884, 2015020927, 2016020077, 2016020559, 2016020562,
    2016020908, 2017020498, 2017020601, 2018020612, 2018020953, 2019020168,
    2019020626, 2019020902, 2022020595, 2022020889,
)


def prepare(seed_cache):
    sources = json.loads((ROOT / "pilot" / "sources.json").read_text())
    seasons, audits = [], []
    for source in sources:
        year = source["year"]
        if year not in YEARS:
            continue
        path = local_pbp(source, seed_cache)
        restarts, audit = extract(path, year, include_event_keys=True, extended=True)
        restarts, goalies = restart_context(path, restarts)
        if year in SHIFT_YEARS:
            restarts = attach_shifts(restarts, read_shifts(local_shifts(year)), goalies)
        audits.append(audit)
        seasons.append(restarts)
        print(f"{year} extracted {len(restarts):,} candidate restarts", flush=True)
    cards = pd.concat(seasons, ignore_index=True)
    date = pd.to_datetime(cards.date)
    cards["month"] = date.dt.month
    cards["week"] = date.dt.to_period("W").astype(str)
    hands = pd.read_csv(BIOS).set_index("playerId").hand
    cards["att_hand"] = cards.draw_taker.map(hands)
    cards["def_hand"] = cards.def_taker.map(hands)
    cards["same_hands"] = cards.att_hand.eq(cards.def_hand)
    cards["hand_dot"] = cards.left.eq(cards.att_hand.eq("L")).astype(int).where(cards.att_hand.notna())
    if cards.duplicated(["game", "draw_event_idx"]).any():
        raise ValueError("The paper dataset has duplicate restarts")
    pd.DataFrame(audits).to_csv(OUT / "linkage_counts.csv", index=False)
    return cards


def subgroup(data, kinds, years=None, freeze_distance=40):
    result = data.loc[data.kind.isin(kinds) &
                      (data.kind.ne("freeze") | data.shot_distance.le(freeze_distance))]
    return result if years is None else result.loc[result.year.isin(years)]


def cluster_variance(data, score, cluster):
    summed = score.groupby([data.year, data[cluster]]).sum()
    groups = summed.groupby(level=0).size()
    return summed.pow(2).groupby(level=0).sum() * groups / (groups - 1)


def levels(data, treatment, outcome, cluster="game"):
    """Return equal-month differences and their conditional score variances."""
    cells = data.groupby(["year", "month", "kind"])[outcome]
    group_means = cells.mean()
    month_counts = group_means.groupby(level=["year", "kind"]).size().unstack()
    if month_counts.isna().any().any() or month_counts.nunique(axis=1).gt(1).any():
        raise ValueError("A year or restart type is missing an entire month")
    months = month_counts.iloc[:, 0]
    scale = data.year.map(months) * cells.transform("size")
    sign = np.where(data.kind.eq(treatment), 1, -1)
    estimate = (data[outcome] * sign / scale).groupby(data.year).sum()
    variance = cluster_variance(data, (data[outcome] - cells.transform("mean")) * sign / scale, cluster)
    return pd.DataFrame({"gap": estimate, "variance": variance})


def team_game_levels(data, treatment, outcome, age=False):
    """Overlap-weight comparisons for the same attacking club in the same game."""
    index = ["year", "month", "game", "home_att"]
    if age:
        data = data.assign(age_band=pd.cut(data.shift_age, [-np.inf, 25, 40, np.inf], right=False))
        index.append("age_band")
    cells = data.groupby(index + ["kind"], observed=True)[outcome]
    counts = cells.size().unstack("kind").dropna()
    means = cells.mean().unstack("kind").loc[counts.index]
    control, = [column for column in counts if column != treatment]
    diff = means[treatment] - means[control]
    overlap = counts[treatment] * counts[control] / counts.sum(axis=1)
    normalized = overlap / overlap.groupby(level=["year", "month"]).transform("sum")
    annual_months = counts.index.to_frame(index=False).groupby("year").month.nunique()
    months = counts.index.get_level_values("year").map(annual_months)
    estimate = (diff * normalized / months).groupby(level="year").sum()
    mean = (diff * normalized).groupby(level=["year", "month"]).transform("sum")
    scores = ((diff - mean) * normalized / months).groupby(level=["year", "game"]).sum()
    games = scores.groupby(level=0).size()
    variance = scores.pow(2).groupby(level=0).sum() * games / (games - 1)
    return pd.DataFrame({"gap": estimate, "variance": variance, "overlap_draws": counts.sum(axis=1).groupby(level="year").sum()})


def state_overlap(data, treatment, outcome):
    """Standardize to a common score, period and home/away mix within each month."""
    data = data.assign(score_band=data.score_margin.clip(-2, 2))
    states = ["month", "period", "home_att", "score_band"]
    counts = data.groupby(states + ["year", "kind"])[outcome].size().unstack(["year", "kind"])
    floor = counts.dropna().min(axis=1)
    month_count = counts.index.get_level_values("month").nunique()
    weight = (floor / floor.groupby(level="month").transform("sum") / month_count).rename("state_weight")
    overlap = data.join(weight, on=states).dropna(subset=["state_weight"])
    cells = overlap.groupby(["year", "kind"] + states)[outcome]
    sign = np.where(overlap.kind.eq(treatment), 1, -1)
    scale = overlap.state_weight * sign / cells.transform("size")
    mean = (overlap[outcome] * scale).groupby(overlap.year).sum()
    variance = cluster_variance(overlap, (overlap[outcome] - cells.transform("mean")) * scale, "game")
    return overlap, pd.DataFrame({"gap": mean, "variance": variance})


def effect(level, pair):
    before, after = pair
    change = level.at[after, "gap"] - level.at[before, "gap"]
    se = np.sqrt(level.at[after, "variance"] + level.at[before, "variance"])
    return change, change - 1.96 * se, change + 1.96 * se


def run_analysis(cards):
    clean = cards.loc[~cards.suspect_period]
    original = subgroup(cards, ["icing", "freeze"], REFORM)
    saved = pd.read_csv(ROOT / "pilot" / "secondary" / "sample.csv").set_index(["year", "icing"]).draws
    counts = original.groupby(["year", "icing"]).size()
    pd.testing.assert_series_equal(counts, saved.loc[counts.index], check_names=False)
    baseline = effect(levels(original, "icing", PRIMARY), REFORM)
    pilot = pd.read_csv(ROOT / "pilot" / "secondary" / "contrasts.csv").query(
        "year == 2020 and outcome == 'att_sog10' and spec == 'main'"
    )[["change", "game_lo", "game_hi"]].iloc[0]
    np.testing.assert_allclose(baseline, pilot.to_numpy(), rtol=0, atol=1e-12)

    estimates, annual = [], []

    def record(data, treatment, control, outcome, pair, spec, cluster="game", *, level=None):
        level = levels(data, treatment, outcome, cluster) if level is None else level
        change, lo, hi = effect(level, pair)
        estimates.append(dict(
            treatment=treatment, control=control, outcome=outcome, before=pair[0], after=pair[1],
            spec=spec, cluster=cluster, change=change, lo=lo, hi=hi,
            n_before=(data.year == pair[0]).sum(), n_after=(data.year == pair[1]).sum(),
            overlap_draws=(level.loc[list(pair), "overlap_draws"].sum() if "overlap_draws" in level else np.nan),
        ))

    record(original, "icing", "freeze", PRIMARY, REFORM, "pilot")
    for control in CONTROLS:
        kinds = ["icing", control]
        history = subgroup(clean, kinds)
        reform = subgroup(clean, kinds, REFORM)
        for outcome in OUTCOMES:
            record(reform, "icing", control, outcome, REFORM, "main")
        gap = levels(history, "icing", PRIMARY)
        annual.append(gap.reset_index().assign(control=control))
        for year in range(2015, 2020):
            pair = (year - 1, year)
            record(subgroup(history, kinds, pair), "icing", control, PRIMARY, pair, "placebo", level=gap)
        record(subgroup(history, kinds, (2019, 2023)), "icing", control, PRIMARY, (2019, 2023),
               "later season", level=gap)
        record(reform, "icing", control, PRIMARY, REFORM, "calendar week", "week")
        for months, label in [([10, 11], "October and November"), ([12, 1, 2], "December through February")]:
            record(reform.loc[reform.month.isin(months)], "icing", control, PRIMARY, REFORM, label)
        record(reform.loc[~reform.tv], "icing", control, PRIMARY, REFORM, "exclude TV timeouts")
        record(reform.loc[~reform.game.isin(OUTDOOR_GAMES)], "icing", control, PRIMARY,
               REFORM, "exclude outdoor games")
        record(reform, "icing", control, PRIMARY, REFORM, "same team and game",
               level=team_game_levels(reform, "icing", PRIMARY))
        state_sample, state_level = state_overlap(reform, "icing", PRIMARY)
        record(state_sample, "icing", control, PRIMARY, REFORM, "score, period and home overlap")
        record(state_sample, "icing", control, PRIMARY, REFORM, "score, period and home adjusted", level=state_level)

        measurable = subgroup(clean, kinds, SHIFT_YEARS)
        overlap, _ = common_age_sample(measurable)
        adjusted = adjusted_contrasts(overlap)
        overlap_reform = overlap.loc[overlap.year.isin(REFORM)]
        for pair in (BEFORE, REFORM):
            selected = overlap.loc[overlap.year.isin(pair)]
            record(selected, "icing", control, PRIMARY, pair, "shift overlap")
            new = adjusted.loc[pair[1]]
            estimates.append(dict(
                treatment="icing", control=control, outcome=PRIMARY, before=pair[0], after=pair[1],
                spec="shift adjusted", cluster="game", change=new.change, lo=new.game_lo, hi=new.game_hi,
                n_before=(selected.year == pair[0]).sum(), n_after=(selected.year == pair[1]).sum(),
            ))
        record(overlap_reform, "icing", control, PRIMARY, REFORM, "same team and game by shift age",
               level=team_game_levels(overlap_reform, "icing", PRIMARY, age=True))

        for same, name in [(True, "same shooting hand"), (False, "opposite shooting hands")]:
            selected = reform.loc[reform.same_hands.eq(same) & reform.att_hand.notna() & reform.def_hand.notna()]
            for outcome in ("hand_dot", PRIMARY):
                record(selected, "icing", control, outcome, REFORM, name)

    for distance in (25, 60):
        selected = subgroup(clean, ["icing", "freeze"], REFORM, freeze_distance=distance)
        record(selected, "icing", "freeze", PRIMARY, REFORM, f"freeze within {distance} ft")
    for label, valid_blocks in [("blocks at least 50 ft from center", clean.block_x_abs.ge(50)),
                                ("same-second blocks", clean.block_delay.eq(0))]:
        selected = subgroup(clean.loc[clean.icing.eq(1) | valid_blocks], ["icing", "netting"], REFORM)
        record(selected, "icing", "netting", PRIMARY, REFORM, label)
    for pair in (BEFORE, REFORM):
        record(subgroup(clean, ["netting", "freeze"], pair), "netting", "freeze", PRIMARY, pair,
               "comparison groups")
    pd.DataFrame(estimates).to_csv(OUT / "estimates.csv", index=False)
    pd.concat(annual).to_csv(OUT / "season_gaps.csv", index=False)

    main = clean.loc[clean.kind.ne("freeze") | clean.shot_distance.le(40)]
    group = main.groupby(["year", "month", "kind"])
    means = group[[PRIMARY, "left", "win", "att_goal20", "shift_age"]].mean()
    composition = means.groupby(["year", "kind"]).mean()
    counts = main.groupby(["year", "kind"]).agg(restarts=("game", "size"), games=("game", "nunique"),
                                                shifts_measured=("shift_age", "count"))
    counts.join(composition).to_csv(OUT / "sample_summary.csv")
    main_reform = subgroup(clean, ["icing", "freeze"], REFORM)
    exclusions = [
        dict(team=team, change=effect(levels(main_reform.loc[main_reform.attacking_team.ne(team)],
                                               "icing", PRIMARY), REFORM)[0])
        for team in sorted(main_reform.attacking_team.unique())
    ]
    pd.DataFrame(exclusions).to_csv(OUT / "leave_one_team_out.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-cache", type=Path, help="Local directory with pilot Parquet files")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cards = prepare(args.seed_cache)
    cards.to_parquet(OUT / "restarts.parquet", index=False)
    run_analysis(cards)
    print(OUT / "estimates.csv")


if __name__ == "__main__":
    main()
