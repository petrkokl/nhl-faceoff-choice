"""Select replay icings by game, event eligibility and chronological order."""

import numpy as np
import pandas as pd

from research.baseline import PBP, ROOT


REPLAYS = {
    2017030226: "0AMIEzrA28M",
    2017030415: "hDlqSBT4eZQ",
    2018030187: "iZWWm9CGgs0",
    2019020272: "TlK-zKsYTkk",
    2019020803: "60-5C9m7lZo",
    2019020951: "HL94VFb6iyA",
}
COLUMNS = """game_id game_date period period_seconds event_type event_idx reason x y x_fixed
home_skaters away_skaters home_goalie_in away_goalie_in home_abbr away_abbr""".split()
PRE_RULE_PER_GAME = 8


def sample_game(plays, video_id):
    plays = plays.sort_values("event_idx").reset_index(drop=True)
    draw = plays.loc[
        plays.event_type.eq("FACEOFF")
        & plays.event_type.shift().eq("STOP")
        & plays.reason.shift().eq("icing")
        & plays.period.between(1, 3)
        & plays.period.eq(plays.period.shift())
        & plays.period_seconds.eq(plays.period_seconds.shift())
        & plays.home_skaters.eq(5) & plays.away_skaters.eq(5)
        & plays.home_goalie_in.eq(1) & plays.away_goalie_in.eq(1)
        & plays.x.abs().sub(69).abs().le(8) & plays.y.abs().sub(22).abs().le(8)
    ].copy()
    date = pd.Timestamp(plays.game_date.iat[0])
    before = date < pd.Timestamp("2019-10-01")
    if before and len(draw) > PRE_RULE_PER_GAME:
        draw = draw.iloc[np.linspace(0, len(draw) - 1, PRE_RULE_PER_GAME).round().astype(int)].copy()
    draw["clock_remaining"] = draw.period_seconds.map(
        lambda elapsed: f"{(1200 - elapsed) // 60:02d}:{(1200 - elapsed) % 60:02d}"
    )
    draw["attacking_team"] = draw.home_abbr.where(draw.x_fixed.gt(0), draw.away_abbr)
    draw["actual_dot"] = np.where(draw.x.mul(draw.y).gt(0), "left", "right")
    draw["rule_period"] = "before" if before else "after"
    draw["video_id"] = video_id
    return draw[["game_id", "game_date", "rule_period", "period", "clock_remaining", "event_idx",
                 "home_abbr", "away_abbr", "attacking_team", "actual_dot", "x", "y", "video_id"]]


def main():
    seasons = sorted({game // 1_000_000 + 1 for game in REPLAYS})
    plays = pd.concat([pd.read_parquet(PBP / f"pbp-{year}.parquet", columns=COLUMNS)
                       for year in seasons], ignore_index=True)
    samples = [sample_game(plays.loc[plays.game_id.eq(game)], video) for game, video in REPLAYS.items()]
    sample = pd.concat(samples, ignore_index=True)
    out = ROOT / "data" / "video-review"
    out.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out / "sample.csv", index=False)
    print(sample.groupby(["rule_period", "game_id"]).size().to_string())
    observations = out / "observations.csv"
    if observations.is_file():
        codes = pd.read_csv(observations)
        key = ["game_id", "period", "clock_remaining"]
        review = sample.merge(codes, on=key, how="outer", indicator=True, validate="one_to_one")
        if not review["_merge"].eq("both").all():
            raise ValueError("The observations must cover the fixed replay sample exactly")
        review = review.drop(columns="_merge")
        readable = review.release_dot.notna()
        review["relative_to_release"] = np.select(
            [~readable, review.release_dot.eq(review.actual_dot)], ["unknown", "same"], default="opposite",
        )
        review["replay"] = review.apply(
            lambda row: f"https://www.youtube.com/watch?v={row.video_id}&t={max(0, int(row.replay_whistle_s) - 7)}s",
            axis=1,
        )
        review.to_csv(out / "coded.csv", index=False)
        print(review.groupby(["rule_period", "release_confidence", "relative_to_release"]).size().to_string())


if __name__ == "__main__":
    main()
