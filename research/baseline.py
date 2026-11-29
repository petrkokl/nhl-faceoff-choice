"""Reproduce the pilot's two-season comparison using verified local inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import pandas as pd

from pilot.fetch import dl
from pilot.secondary.policy import extract, summarize, within_game


ROOT = Path(__file__).resolve().parents[1]
PBP = ROOT / "data" / "pbp"
YEARS = (2019, 2020)
INTERVAL = ["change", "game_lo", "game_hi"]


def verify(path, source):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != source["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")


def local_pbp(source, seed_cache):
    path = PBP / f"pbp-{source['year']}.parquet"
    if path.is_file():
        verify(path, source)
        return path

    PBP.mkdir(parents=True, exist_ok=True)
    cached = seed_cache / path.name if seed_cache else None
    with TemporaryDirectory(dir=PBP) as directory:
        staged = Path(directory) / path.name
        if cached and cached.is_file():
            copyfile(cached, staged)
        else:
            dl(source["url"], staged)
        verify(staged, source)
        staged.replace(path)
    return path


def reform_rows(frame):
    return frame.loc[frame.year.eq(YEARS[-1])].set_index("outcome")[INTERVAL].sort_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-cache", type=Path, help="Local directory with pilot Parquet files")
    args = parser.parse_args()
    sources = json.loads((ROOT / "pilot" / "sources.json").read_text())
    samples = []
    for source in sources:
        year = source["year"]
        if year in YEARS:
            sample, _ = extract(local_pbp(source, args.seed_cache), year)
            samples.append(sample[sample.icing.eq(1) | sample.shot_distance.le(40)])
    restarts = pd.concat(samples, ignore_index=True)
    _, contrasts = summarize(restarts)
    matched = within_game(restarts)

    expected_dir = ROOT / "pilot" / "secondary"
    expected = pd.read_csv(expected_dir / "contrasts.csv").query("spec == 'main'")
    expected_matched = pd.read_csv(expected_dir / "within_game.csv")
    for actual, saved in [(contrasts, expected), (matched, expected_matched)]:
        pd.testing.assert_frame_equal(
            reform_rows(actual), reform_rows(saved), rtol=0, atol=1e-10,
        )
    counts = restarts.groupby(["year", "icing"]).size().sort_index()
    saved_counts = pd.read_csv(expected_dir / "sample.csv").set_index(["year", "icing"])["draws"]
    pd.testing.assert_series_equal(counts, saved_counts.loc[counts.index], check_names=False)
    print(counts.unstack().rename(columns={0: "Close freeze", 1: "Icing"}).to_string())
    print("\nAttacking shot on goal within 10 seconds, change per 100 restarts")
    for label, result in [("October–February", contrasts), ("Same team and game", matched)]:
        change, lo, hi = result.query("year == 2020 and outcome == 'att_sog10'")[INTERVAL].iloc[0] * 100
        print(f"{label}: {change:+.2f} [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
