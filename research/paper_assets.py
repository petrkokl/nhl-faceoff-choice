"""Build the manuscript tables and vector chart from the analysis outputs."""

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research.paper_analysis import OUT, PRIMARY, REFORM, ROOT


DEST = ROOT / "paper" / "generated"
NAMES = {"icing": "Icing", "freeze": "Close goalie freeze", "netting": "Defensive block into netting"}
PAIR_NAMES = {"freeze": "Close freezes", "netting": "Blocks into netting"}
BEFORE = (2018, 2019)


def write_table(filename, columns, header, rows):
    body = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", line(header), r"\midrule"]
    body.extend(line(row) if isinstance(row, list) else row for row in rows)
    body.extend([r"\bottomrule", r"\end{tabular}"])
    (DEST / filename).write_text("\n".join(body) + "\n")


def line(parts):
    return " & ".join(map(str, parts)) + r" \\"


def point(value):
    points = 100 * value
    precision = 3 if 0.0005 <= abs(points) < 0.005 else 2
    return f"{points:+.{precision}f}".replace("-", "$-$")


def interval(row):
    return f"{point(row.change)} [{point(row.lo)}, {point(row.hi)}]"


def row_for(estimates, control, spec, outcome=PRIMARY, pair=REFORM):
    rows = estimates.loc[
        estimates.treatment.eq("icing") & estimates.control.eq(control) & estimates.spec.eq(spec)
        & estimates.outcome.eq(outcome) & estimates.before.eq(pair[0]) & estimates.after.eq(pair[1])
    ]
    if len(rows) != 1:
        raise ValueError((control, spec, outcome, pair, len(rows)))
    return rows.iloc[0]


def sample_table(summary):
    rows = []
    for year, label in [(2019, "2018--19"), (2020, "2019--20")]:
        for i, kind in enumerate(NAMES):
            row = summary.loc[(year, kind)]
            rows.append([
                label if i == 0 else "", NAMES[kind], f"{int(row.restarts):,}",
                f"{row.att_sog10 * 100:.2f}", f"{row.win * 100:.2f}", f"{row.left * 100:.2f}",
            ])
        if year == 2019:
            rows.append(r"\addlinespace")
    write_table("sample.tex", "llrrrr", ["Season", "Restart", "Draws", "Shot in 10 s", "Win", "Left dot"], rows)


def comparison_table(estimates):
    cases = [
        ("All eligible draws", "main", REFORM),
        ("Shift overlap, unadjusted", "shift overlap", REFORM),
        ("Standardized for shift age", "shift adjusted", REFORM),
        ("Same attacking club and game", "same team and game", REFORM),
        ("Same club, game, and shift-age band", "same team and game by shift age", REFORM),
        ("Pre-rule transition, 2017--18 to 2018--19", "placebo", BEFORE),
        ("Later season, 2018--19 to 2022--23", "later season", (2019, 2023)),
    ]
    rows = [[name, *(interval(row_for(estimates, k, spec, pair=pair)) for k in PAIR_NAMES)]
            for name, spec, pair in cases]
    write_table("comparison.tex", "lrr", ["Specification", *PAIR_NAMES.values()], rows)


def outcomes_table(estimates):
    outcomes = [
        ("Attacking shot on goal, 5 s", "att_sog5"),
        ("Attacking shot on goal, 15 s", "att_sog15"),
        ("Attacking shot on goal, 20 s", "att_sog20"),
        ("Attacking team wins draw", "win"),
        ("Net unblocked attempts, 20 s", "net_unblocked20"),
        ("Net shots on goal within 30 ft, 20 s", "net_close_sog20"),
        ("Attacking goal, 20 s", "att_goal20"),
    ]
    rows = [[name, *(interval(row_for(estimates, k, "main", outcome=outcome)) for k in PAIR_NAMES)]
            for name, outcome in outcomes]
    write_table("outcomes.tex", "lrr", ["Outcome", *PAIR_NAMES.values()], rows)


def robustness_table(estimates):
    checks = [
        ("Calendar-week intervals", "calendar week", None),
        ("October and November", "October and November", None),
        ("December through February", "December through February", None),
        ("Exclude recorded TV timeouts", "exclude TV timeouts", None),
        ("Exclude outdoor games", "exclude outdoor games", None),
        ("Score, period, and home overlap", "score, period and home overlap", None),
        ("Standardized for score, period, and home", "score, period and home adjusted", None),
        ("Freeze within 25 feet", "freeze within 25 ft", "freeze"),
        ("Freeze within 60 feet", "freeze within 60 ft", "freeze"),
        ("Block at least 50 feet from center", "blocks at least 50 ft from center", "netting"),
        ("Block and whistle in same second", "same-second blocks", "netting"),
    ]
    rows = [[
        label,
        *(interval(row_for(estimates, k, spec)) if group in (None, k) else "n/a" for k in PAIR_NAMES),
    ] for label, spec, group in checks]
    write_table("robustness.tex", "lrr", ["Specification", *PAIR_NAMES.values()], rows)


def audit_table(audit):
    rows = []
    for kind, name in NAMES.items():
        row = audit.loc[kind]
        rows.append([
            name, row.draws, row.matched, row.same_clock_reason,
            "n/a" if kind == "icing" else row.prior_event_in_window, row.ten_second_outcome_agrees,
        ])
    write_table("audit.tex", "lrrrrr", ["Restart", "Audited", "Matched draw", "Reason", "Prior play", "Shot outcome"], rows)


def full_feed_table(estimates):
    cases = [
        ("Pinned season extract", "pinned extract"),
        ("Matched, raw event order", "matched, raw event order"),
        ("Matched, elapsed-time order", "matched, elapsed-time order"),
        ("Matched, allow terminal saved shot", "matched, allow terminal saved shot"),
        ("Reselected, adjacent records", "reselected, adjacent records"),
        ("Reselected, intervening records allowed", "reselected, intervening records allowed"),
    ]
    estimates = estimates.set_index(["spec", "control"])
    if not estimates.index.is_unique:
        raise ValueError("Duplicate full-window audit estimates")
    rows = [[label, *(interval(estimates.loc[(spec, control)]) for control in PAIR_NAMES)]
            for label, spec in cases]
    write_table("full_feed.tex", "lrr", ["Specification", *PAIR_NAMES.values()], rows)


def choice_table(cards):
    data = cards.loc[cards.year.isin(REFORM) & ~cards.suspect_period & cards.att_hand.notna()
                     & cards.def_hand.notna() & (cards.kind.eq("icing") | cards.shot_distance.le(40))]
    means = data.groupby(["year", "kind", "same_hands", "month"]).hand_dot.mean().groupby(level=[0, 1, 2]).mean()
    rows = []
    for same, label in [(True, "Same"), (False, "Opposite")]:
        for i, kind in enumerate(["icing", "freeze"]):
            number = [f"{100 * means.loc[(year, kind, same)]:.2f}" for year in REFORM]
            rows.append([label if i == 0 else "", NAMES[kind], *number])
        if same:
            rows.append(r"\addlinespace")
    write_table("choice.tex", "llrr", ["Handedness", "Restart", "2018--19", "2019--20"], rows)


def season_plot(frame):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.5, 3.25), layout="constrained")
    styles = {"freeze": ("#163f59", "o", -0.10), "netting": ("#9d482b", "D", 0.10)}
    for kind, (color, marker, offset) in styles.items():
        series = frame.loc[frame.control.eq(kind)].sort_values("year")
        x = series.year.to_numpy() + offset
        g = series.gap.to_numpy() * 100
        err = 1.96 * np.sqrt(series.variance.to_numpy()) * 100
        ax.plot(x[:7], g[:7], color=color, linewidth=1.4, alpha=0.9)
        ax.errorbar(x, g, yerr=err, fmt=marker, ms=4.5, capsize=3, color=color,
                    elinewidth=0.9, label=PAIR_NAMES[kind])
    ax.axhline(0, color="#787f85", lw=0.8)
    ax.axvline(2019.5, color="#767c81", ls="--", lw=1)
    ax.text(2019.59, 0.98, "Rule change", transform=ax.get_xaxis_transform(), va="top", fontsize=8.5)
    ax.set_xticks([2014, 2015, 2016, 2017, 2018, 2019, 2020, 2023])
    ax.set_xlabel("Season ending year")
    ax.set_ylabel("Icing minus benchmark\n(shot-rate gap, percentage points)")
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(DEST / "season_gaps.pdf")
    plt.close(fig)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    estimates = pd.read_csv(OUT / "estimates.csv")
    sample_table(pd.read_csv(OUT / "sample_summary.csv").set_index(["year", "kind"]))
    comparison_table(estimates)
    outcomes_table(estimates)
    robustness_table(estimates)
    audit_table(pd.read_csv(OUT / "official_feed_summary.csv").set_index("restart"))
    full_feed_table(pd.read_csv(OUT / "full_feed_estimates.csv"))
    choice_table(pd.read_parquet(OUT / "restarts.parquet"))
    season_plot(pd.read_csv(OUT / "season_gaps.csv"))
    print(DEST)


if __name__ == "__main__":
    main()
