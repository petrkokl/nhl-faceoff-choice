"""Estimate October-February contrasts between icing and close-shot goalie stoppages.

Requires pandas, numpy and pyarrow. Example: python policy.py /tmp/nhl-faceoff-pilot
Input files are fastRhockey play_by_play_lite_{endingyear}.parquet, saved as pbp-{endingyear}.parquet.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

DEST = Path(__file__).resolve().parent
COLS = """game_id event_idx event_type reason secondaryReason event_team_type game_date
period game_seconds x y x_fixed shot_distance home_skaters away_skaters home_goalie_in
away_goalie_in season_type home_score away_score event_player_1_id event_player_2_id""".split()
OUTCOMES = ["win", "att_sog10", "att_sog20", "opp_sog20", "net_unblocked20", "net_close_sog20"]
BARRIERS = {"PENALTY", "FACEOFF", "STOP", "PERIOD_END", "PERIOD_START", "GAME_END"}
SHOTS = {"SHOT", "GOAL", "MISSED_SHOT"}


def extract(path, year, *, include_event_keys=False, extended=False):
    extra_cols = ["event_player_1_type", "event_player_2_type", "home_abbr", "away_abbr"] if extended else []
    d = pd.read_parquet(path, columns=COLS + extra_cols)
    date = pd.to_datetime(d.game_date)
    d = d.loc[(d.season_type == "R") & (d.period <= 3) & date.dt.month.isin([10,11,12,1,2])].copy()
    d = d.sort_values(["game_id", "event_idx"], kind="stable").reset_index(drop=True)
    assert not d.duplicated(["game_id","event_idx"]).any()
    # Some historical game logs contain clock corrections. Check time order locally.
    ev = d.event_type.to_numpy()
    sec = d.game_seconds.to_numpy()
    period = d.period.to_numpy()
    game = d.game_id.to_numpy()
    team = d.event_team_type.to_numpy()
    x = d.x.to_numpy()
    xf = d.x_fixed.to_numpy()
    distance = d.shot_distance.to_numpy()
    date = pd.to_datetime(d.game_date).dt.strftime("%Y-%m-%d").to_numpy()
    # Home attacks positive standardized x. Verify against close shots independently
    # using the recorded team; shot_distance may itself use the standardized axis.
    near = (ev == "SHOT") & (distance <= 40) & np.isin(team, ["home", "away"])
    assert ((xf[near] > 0) == (team[near] == "home")).mean() > .99
    eligible = ((d.event_type == "FACEOFF") & d.event_team_type.isin(["home", "away"]) &
                (d.home_skaters == 5) & (d.away_skaters == 5) & (d.home_goalie_in == 1) &
                (d.away_goalie_in == 1) & ((d.x.abs()-69).abs() <= 8) & ((d.y.abs()-22).abs() <= 8) &
                ((d.x_fixed.abs()-69).abs() <= 8) & (d.event_type.shift() == "STOP") &
                (d.game_id == d.game_id.shift()) & (d.period == d.period.shift()) &
                (d.game_seconds == d.game_seconds.shift()) &
                (d.secondaryReason.shift().isna() | d.secondaryReason.shift().eq("tv-timeout")))
    reason = d.reason.shift()
    icing = (eligible & reason.eq("icing")).to_numpy()
    freeze = (eligible & reason.eq("goalie-stopped-after-sog")).to_numpy()
    netting = np.zeros(len(d), dtype=bool)
    if extended:
        block = d.shift(2)
        netting = (
            eligible & reason.eq("puck-in-netting")
            & block.event_type.eq("BLOCKED_SHOT") & block.event_player_1_type.eq("Shooter")
            & block.event_player_2_type.eq("Blocker")
            & block.event_team_type.eq(d.x_fixed.gt(0).map({True: "away", False: "home"}))
            & block.game_id.eq(d.game_id) & block.period.eq(d.period)
            & d.game_seconds.sub(block.game_seconds).between(0, 2)
            & block.x.mul(d.x).gt(0) & block.x.abs().ge(30)
        ).to_numpy()
    secondary = d.secondaryReason.to_numpy()
    output = []
    for i in np.flatnonzero(icing | freeze | netting):
        att = "home" if xf[i] > 0 else "away"
        if freeze[i]:
            j = i - 2
            if (j < 0 or game[j] != game[i] or period[j] != period[i] or ev[j] != "SHOT" or
                not 0 <= sec[i] - sec[j] <= 2 or team[j] != att or np.sign(x[j]) != np.sign(x[i])
                or not (0 < distance[j] <= 60)):
                continue
        start = dict(left=int(x[i]*d.y.iat[i]>0),
                     def_taker=(d.event_player_2_id.iat[i] if team[i]==att else d.event_player_1_id.iat[i]),
                     year=year, game=game[i], date=date[i], icing=int(icing[i]),
                     shot_distance=distance[i-2] if freeze[i] else np.nan,
                     tv=secondary[i-1] == "tv-timeout", home_att=int(att=="home"),
                     tied=int(d.home_score.iat[i]==d.away_score.iat[i]), period=period[i],
                     draw_taker=(d.event_player_1_id.iat[i] if team[i]==att else d.event_player_2_id.iat[i]),
                     win=int(team[i] == att))
        if include_event_keys:
            start.update(draw_event_idx=d.event_idx.iat[i], stop_event_idx=d.event_idx.iat[i-1])
        if extended:
            attacking_home = att == "home"
            score_margin = d.home_score.iat[i] - d.away_score.iat[i]
            start.update(
                kind="icing" if icing[i] else "netting" if netting[i] else "freeze",
                attacking_team=d.home_abbr.iat[i] if attacking_home else d.away_abbr.iat[i],
                score_margin=score_margin if attacking_home else -score_margin,
                block_x_abs=abs(x[i-2]) if netting[i] else np.nan,
                block_delay=sec[i]-sec[i-2] if netting[i] else np.nan,
                att_sog5=0, att_sog15=0, att_goal20=0,
            )
        start.update({s:0 for s in OUTCOMES if s != "win"})
        for k in range(i+1, len(d)):
            elapsed = sec[k]-sec[i]
            if (game[k] != game[i] or period[k] != period[i] or elapsed < 0 or elapsed > 20
                or ev[k] in BARRIERS):
                break
            if ev[k] not in SHOTS:
                continue
            assert team[k] in ("home","away")
            attack = team[k] == att
            sign = 1 if attack else -1
            start["net_unblocked20"] += sign
            if ev[k] in ("SHOT", "GOAL"):
                start["att_sog10"] = max(start["att_sog10"], int(attack and elapsed <= 10))
                start["att_sog20"] = max(start["att_sog20"], int(attack))
                start["opp_sog20"] = max(start["opp_sog20"], int(not attack))
                if 0 < distance[k] <= 30:
                    start["net_close_sog20"] += sign
                if extended and attack:
                    start["att_sog5"] = max(start["att_sog5"], int(elapsed <= 5))
                    start["att_sog15"] = max(start["att_sog15"], int(elapsed <= 15))
                    start["att_goal20"] = int(ev[k] == "GOAL")
                if ev[k] == "GOAL":
                    break
        output.append(start)
    freeze_distances = [r["shot_distance"] for r in output if pd.notna(r["shot_distance"])]
    audit = dict(year=year, games=d.game_id.nunique(), matched_icing=icing.sum(),
                 matched_freezes=freeze.sum(),
                 close60=len(freeze_distances),
                 close40=sum(distance <= 40 for distance in freeze_distances),
                 clock_decreases=int((d.groupby(["game_id","period"]).game_seconds.diff()<0).sum()))
    return pd.DataFrame(output), audit


def summarize(d):
    # Each of the five calendar months receives equal weight in each season/group.
    d = d.copy()
    d["month"] = pd.to_datetime(d.date).dt.month
    d["week"] = pd.to_datetime(d.date).dt.to_period("W").astype(str)
    d["sign"] = np.where(d.icing,1.,-1.)
    stats, scores = [], []
    for year, season in d.groupby("year"):
        score = season[['year','game','week']].copy()
        for outcome in OUTCOMES:
            groups = season.groupby(["month","icing"])[outcome]
            monthly = groups.mean().unstack()
            assert len(monthly) == 5 and monthly.notna().all().all()
            mu = monthly.mean()
            stats.append(dict(year=year,outcome=outcome,icing=mu[1],control=mu[0],gap=mu[1]-mu[0]))
            score[outcome] = (season[outcome]-groups.transform("mean")) * season.sign / (5*groups.transform("size"))
        scores.append(score)
    levels = pd.DataFrame(stats)
    scores = pd.concat(scores)
    contrasts = []
    for year in sorted(d.year.unique())[1:]:
        for outcome in OUTCOMES:
            a = levels.loc[(levels.year==year)&(levels.outcome==outcome),"gap"].iloc[0]
            b = levels.loc[(levels.year==year-1)&(levels.outcome==outcome),"gap"].iloc[0]
            record = dict(year=year,outcome=outcome,change=a-b)
            for cluster in ["game","week"]:
                c = scores[scores.year.isin([year-1,year])].groupby(["year",cluster])[outcome].sum()
                variances = c.pow(2).groupby(level=0).sum()
                counts = c.groupby(level=0).size()
                se = np.sqrt((variances*counts/(counts-1)).sum())
                record[cluster+"_lo"] = a-b-1.96*se
                record[cluster+"_hi"] = a-b+1.96*se
            contrasts.append(record)
    return levels, pd.DataFrame(contrasts)


def within_game(data):
    """Compare the same attacking club in the same game; overlap weight nI*nC/(nI+nC)."""
    data = data.copy()
    data["month"] = pd.to_datetime(data.date).dt.month
    cells = data.groupby(["year", "month", "game", "home_att", "icing"])
    means = cells[OUTCOMES].mean().unstack("icing")
    counts = cells.size().unstack("icing").dropna()
    weight = counts[1] * counts[0] / counts.sum(axis=1)
    diffs = (means.xs(1, axis=1, level="icing") - means.xs(0, axis=1, level="icing")).loc[counts.index]
    rows = []
    for year, sub in diffs.groupby(level="year"):
        w = weight.loc[sub.index]
        monthly_weight = w.groupby(level="month").transform("sum")
        norm = w / monthly_weight / 5
        monthly = sub.mul(w/monthly_weight, axis=0).groupby(level="month").transform("sum")
        scores = (sub-monthly).mul(norm, axis=0).groupby(level="game").sum()
        levels = sub.mul(norm, axis=0).sum()
        for outcome in OUTCOMES:
            rows.append(dict(year=year, outcome=outcome, gap=levels[outcome],
                             variance=scores[outcome].pow(2).sum()*len(scores)/(len(scores)-1),
                             overlap_team_games=len(sub), games=len(scores)))
    result = pd.DataFrame(rows).sort_values(["outcome", "year"])
    result["change"] = result.groupby("outcome").gap.diff()
    margin = 1.96*np.sqrt(result.variance + result.groupby("outcome").variance.shift())
    result["game_lo"] = result.change - margin
    result["game_hi"] = result.change + margin
    return result


def main():
    base = Path(sys.argv[1])
    samples, audits = [], []
    for y in range(2014,2021):
        sample, audit = extract(base/f"pbp-{y}.parquet", y)
        samples.append(sample)
        audits.append(audit)
    pd.DataFrame(audits).to_csv(DEST/"linkage.csv",index=False)
    data = pd.concat(samples,ignore_index=True)
    all_levels, all_contrasts = [], []
    for label, limit, no_tv in [("main",40,False),("close25",25,False),("close60",60,False),("no_tv",40,True)]:
        subset = data[(data.icing.eq(1) | (data.shot_distance<=limit)) & (~data.tv if no_tv else True)]
        if label == "main":
            within_game(subset).to_csv(DEST/"within_game.csv", index=False)
            comp = (subset.groupby(["year","icing"]).agg(draws=("game","size"),games=("game","nunique"),
                    home_attack_share=("home_att","mean"),tie_share=("tied","mean"),
                    tv_share=("tv","mean"),takers=("draw_taker","nunique")))
            comp.to_csv(DEST/"sample.csv")
            takers = subset.groupby(["year","icing","draw_taker"]).size().rename("n").reset_index()
            takers["weight"] = takers.n/takers.groupby(["year","icing"]).n.transform("sum")
            churn = []
            for y in sorted(subset.year.unique())[1:]:
                for t in [0,1]:
                    shares = takers[(takers.year.isin([y-1,y])) & (takers.icing==t)].pivot(index="draw_taker",columns="year",values="weight").fillna(0)
                    churn.append(dict(year=y,icing=t,turnover=.5*(shares[y]-shares[y-1]).abs().sum(),new_taker_share=shares.loc[shares[y-1]==0,y].sum()))
            pd.DataFrame(churn).to_csv(DEST/"takers.csv",index=False)
        levels, contrasts = summarize(subset)
        all_levels.append(levels.assign(spec=label)); all_contrasts.append(contrasts.assign(spec=label))
    # A later full season checks persistence only; it is never pooled into the reform estimate.
    later, _ = extract(base/"pbp-2023.parquet", 2023)
    comparison = pd.concat([samples[-1],later],ignore_index=True)
    comparison = comparison[comparison.icing.eq(1) | comparison.shot_distance.le(40)].copy()
    comparison["month"] = pd.to_datetime(comparison.date).dt.month
    long_levels = comparison.groupby(["year","month","icing"])[OUTCOMES].mean().groupby(["year","icing"]).mean()
    long_levels.to_csv(DEST/"later_season.csv")
    pd.concat(all_levels).to_csv(DEST/"rates.csv",index=False)
    pd.concat(all_contrasts).to_csv(DEST/"contrasts.csv",index=False)

if __name__ == "__main__":
    main()
