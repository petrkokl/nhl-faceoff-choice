"""Join defending shift ages and compare the 2019 reform with a pre-rule transition."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from pilot.fetch import dl
from pilot.secondary.policy import SHOTS, extract, summarize
from research.baseline import ROOT, local_pbp, verify
from research.shift_audit import audit_rows, seconds


YEARS = (2018, 2019, 2020)
SHIFT_DIR = ROOT / "data" / "shifts"
OUTPUT_DIR = ROOT / "data" / "shift-comparison"
SHIFT_REVISION = "331e6a67476069641cd5221dc46fac161953b12d"
SHIFT_SHA256 = {
    2018: "6455e6a69f466d72584c9391ecf8f8ffc28b16ef16de17a326097286cc8f7000",
    2019: "d67d8f61a16602706b80c3b3b174e8584f3c306d291e377a55f77a9649089b3a",
    2020: "8711d241f4ee789dae8ee44f526f3c58de7ad1ca32f423c585567a3ee6313f0d",
}
AGE_EDGES = [0, 20, 30, 40, 50, np.inf]
AGE_LABELS = ["0–19", "20–29", "30–39", "40–49", "50+"]
OUTCOME = "att_sog10"


def local_shifts(year):
    name = f"NHL_SCS_{year - 1}{year}.parquet"
    path = SHIFT_DIR / name
    source = {"sha256": SHIFT_SHA256[year]}
    if not path.is_file():
        SHIFT_DIR.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/RentoSaijo/NHL_DB/resolve/{SHIFT_REVISION}/data/game/scs/{name}"
        with TemporaryDirectory(dir=SHIFT_DIR) as directory:
            staged = Path(directory) / name
            dl(url, staged)
            verify(staged, source)
            staged.replace(path)
    verify(path, source)
    return path


def read_shifts(path):
    columns = {
        "gameId": "game",
        "teamId": "team",
        "playerId": "player",
        "periodNumber": "period",
        "startSecondsElapsedInPeriod": "start",
        "endSecondsElapsedInPeriod": "end",
    }
    shifts = pd.read_parquet(path, columns=list(columns)).rename(columns=columns)
    valid = shifts.period.between(1, 3) & shifts.start.ge(0) & shifts.start.lt(shifts.end) & shifts.end.le(1200)
    return shifts.loc[valid].drop_duplicates().astype({"end": "int16"})


def restart_context(path, restarts):
    columns = """game_id event_idx event_type event_team_type period period_seconds
    event_goalie_id home_goalie_id away_goalie_id x x_fixed""".split()
    events = pd.read_parquet(path, columns=columns).rename(columns={"game_id": "game"})
    events = events.loc[events.game.isin(restarts.game)]
    goalies = (
        events.melt(id_vars="game", value_vars=["event_goalie_id", "home_goalie_id", "away_goalie_id"])
        .dropna(subset=["value"]).loc[lambda d: d.value.gt(0), ["game", "value"]].drop_duplicates()
        .groupby("game").value.agg(lambda players: frozenset(map(int, players)))
    ).to_dict()
    shots = events.loc[events.event_type.isin(SHOTS) & events.x.abs().gt(35) & events.x_fixed.notna()
                       & events.event_team_type.isin(["home", "away"])]
    agreement = shots.x_fixed.gt(0).eq(shots.event_team_type.eq("home"))
    suspect_periods = agreement.groupby([shots.game, shots.period]).mean().le(0.5).rename("suspect_period")
    clocks = events[["game", "period", "event_idx", "period_seconds"]].rename(columns={
        "event_idx": "stop_event_idx", "period_seconds": "stop_seconds",
    })
    context = restarts.merge(clocks, on=["game", "period", "stop_event_idx"], validate="one_to_one")
    if len(context) != len(restarts):
        raise ValueError("Could not recover the whistle clock for every extracted restart")
    context = context.join(suspect_periods, on=["game", "period"])
    context["suspect_period"] = context.suspect_period.fillna(True)
    return context, goalies


def attach_shifts(restarts, shifts, goalies):
    teams = shifts[["game", "player", "team"]].drop_duplicates()
    links = teams.drop_duplicates(["game", "player"], keep=False).rename(columns={"player": "def_taker"})
    restarts = restarts.merge(links, how="left", on=["game", "def_taker"], validate="many_to_one")
    intervals = {
        key: values[["player", "start", "end"]].to_numpy()
        for key, values in shifts.groupby(["game", "period", "team"], sort=False)
    }
    empty = np.empty((0, 3), dtype=int)
    coverage = []
    for row in restarts.itertuples(index=False):
        times = intervals.get((row.game, row.period, row.team), empty)
        t = row.stop_seconds
        before = times[(times[:, 1] < t) & (t <= times[:, 2])]
        goalie_ids = goalies.get(row.game, frozenset())
        skaters = sorted((player, t - start) for player, start, _ in before if player not in goalie_ids)
        has_goalie = sum(player in goalie_ids for player, _, _ in before) == 1
        valid_five = len(skaters) == len({player for player, _ in skaters}) == 5 and has_goalie
        coverage.append((
            len({player for player, _ in skaters}), has_goalie,
            any(start == t or end == t for _, start, end in times),
            float(np.mean([age for _, age in skaters])) if valid_five else np.nan,
            " ".join(f"{player}={int(age)}" for player, age in skaters),
        ))
    columns = ["pre_skaters", "has_pre_goalie", "change_at_whistle", "shift_age", "pre_players_and_ages"]
    return restarts.join(pd.DataFrame(coverage, columns=columns, index=restarts.index))


def validate_against_nhl(joined):
    audit = pd.DataFrame(audit_rows())
    audit["stop_seconds"] = audit.clock.map(seconds)
    audit["icing"] = audit.reason.eq("icing").astype(int)
    keys = ["game", "period", "stop_seconds", "icing", "def_taker"]
    audit = audit.rename(columns={"defending_taker": "def_taker"})
    check = audit.merge(joined, on=keys, how="left", suffixes=("_nhl", "_bulk"),
                        indicator="pilot_join", validate="one_to_one")
    check["players_and_ages_agree"] = check.pre_players_and_ages_nhl.eq(check.pre_players_and_ages_bulk)
    return check


def common_age_sample(data):
    valid = data.loc[~data.suspect_period & data.shift_age.notna()].copy()
    valid["age_band"] = pd.cut(valid.shift_age, AGE_EDGES, labels=AGE_LABELS, right=False)
    counts = valid.groupby(["month", "age_band", "year", "icing"], observed=True).size().unstack(["year", "icing"])
    support = counts.dropna()
    if support.index.get_level_values("month").nunique() != 5 or support.shape[1] != 2 * len(YEARS):
        raise ValueError("Insufficient overlap in shift lengths across seasons and restart types")
    smallest_cell = support.min(axis=1)
    weights = (smallest_cell / smallest_cell.groupby(level="month").transform("sum") / 5).rename("weight")
    return valid.join(weights, on=["month", "age_band"]).dropna(subset=["weight"]), weights


def adjusted_contrasts(data):
    cells = data.groupby(["year", "icing", "month", "age_band"], observed=True)[OUTCOME]
    means = cells.transform("mean")
    sizes = cells.transform("size")
    sign = 2 * data.icing - 1
    scale = data.weight * sign / sizes
    gap = (data[OUTCOME] * scale).groupby(data.year).sum()
    scores = ((data[OUTCOME] - means) * scale).groupby([data.year, data.game]).sum()
    games = scores.groupby(level=0).size()
    variance = scores.pow(2).groupby(level=0).sum() * games / (games - 1)
    delta = gap.diff()
    margin = 1.96 * np.sqrt(variance + variance.shift())
    return pd.DataFrame({"change": delta, "game_lo": delta - margin, "game_hi": delta + margin}).dropna()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-cache", type=Path, help="Local directory with pilot Parquet files")
    args = parser.parse_args()
    sources = json.loads((ROOT / "pilot" / "sources.json").read_text())
    season_data = []
    for source in sources:
        year = source["year"]
        if year in YEARS:
            path = local_pbp(source, args.seed_cache)
            restarts, _ = extract(path, year, include_event_keys=True)
            main_sample = restarts.loc[restarts.icing.eq(1) | restarts.shot_distance.le(40)]
            context, goalies = restart_context(path, main_sample)
            season_data.append(attach_shifts(context, read_shifts(local_shifts(year)), goalies))
    joined = pd.concat(season_data, ignore_index=True)
    joined["month"] = pd.to_datetime(joined.date).dt.month
    comparable, weights = common_age_sample(joined)
    summary = joined.groupby(["year", "icing"]).agg(
        pilot_restarts=("game", "size"),
        suspect_orientation=("suspect_period", "sum"),
        shift_measured=("shift_age", "count"),
        mean_age_seconds=("shift_age", "mean"),
        change_at_whistle=("change_at_whistle", "sum"),
    )
    summary["comparable_restarts"] = comparable.groupby(["year", "icing"]).size()
    expected = pd.read_csv(ROOT / "pilot" / "secondary" / "sample.csv").set_index(["year", "icing"])
    pd.testing.assert_series_equal(
        summary.pilot_restarts, expected.loc[summary.index, "draws"], check_names=False,
    )

    interval = ["change", "game_lo", "game_hi"]
    estimates = []
    for label, data in [("pilot", joined), ("comparable_raw", comparable)]:
        _, contrasts = summarize(data)
        estimates.append(contrasts.loc[contrasts.outcome.eq(OUTCOME)].set_index("year")[interval].assign(spec=label))
    estimates.append(adjusted_contrasts(comparable).assign(spec="shift_adjusted"))
    results = pd.concat(estimates).reset_index()
    source_audit = validate_against_nhl(joined)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joined.to_parquet(OUTPUT_DIR / "restarts.parquet", index=False)
    summary.to_csv(OUTPUT_DIR / "coverage.csv")
    weights.to_csv(OUTPUT_DIR / "overlap_weights.csv")
    results.to_csv(OUTPUT_DIR / "estimates.csv", index=False)
    source_audit.to_csv(OUTPUT_DIR / "nhl_audit.csv", index=False)
    print(summary.round(2).to_string())
    print(f"Player IDs and shift ages agreed in "
          f"{source_audit.players_and_ages_agree.sum()}/{len(source_audit)} NHL audit cases")
    print(results.assign(**{c: results[c].mul(100).round(2) for c in interval}).to_string(index=False))


if __name__ == "__main__":
    main()
