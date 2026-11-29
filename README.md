# Faceoff Spot Choice and Quick Shots After Icing in the NHL

Code and reference files for reproducing the NHL faceoff analysis. The scripts download the public input files and check their SHA-256 hashes. The repository includes the player lookup, replay coding with timestamps, and the saved Gamecenter audit summaries and estimates used to build the tables.

## Reproduce the estimates and figures

Run from the repository root with Python 3.12 and curl.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m research.paper_analysis
python -m research.paper_assets
```

Estimates are written to `data/paper/`. The seven tables and the figure are written to `paper/generated/`. Multiplying by 100 expresses binary-outcome estimates in percentage points and net event counts per 100 restarts.

The play-by-play URLs and file hashes are in [the source manifest](pilot/sources.json). The three shift files are pinned in [the shift loader](research/shift_comparison.py). The two sources draw on NHL event and shift records. [Play-by-play releases](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_pbp_lite) · [Shift files](https://huggingface.co/datasets/RentoSaijo/NHL_DB/tree/331e6a67476069641cd5221dc46fac161953b12d/data/game/scs)

## Re-run the audits

After building the restart table, run these commands to reproduce the Gamecenter comparisons, check recorded shift times, and regenerate the replay sample.

```sh
python -m research.paper_audit
python -m research.full_feed_audit
python -m research.shift_comparison
python -m research.default_side
python -m research.video_sample
```

The full Gamecenter audit covers 1,999 games. It downloads and caches the game files under `data/paper/full_feed_cache/`. Pass `--cache-dir` to use a different directory. The NHL can revise historical records. Compare the newly written hashes with the tracked copy of [full_feed_checksums.csv](data/paper/full_feed_checksums.csv) if results differ.

The replay script joins the fixed sample to [the recorded observations](data/video-review/observations.csv). The [coded replay file](data/video-review/coded.csv) includes the game clock, the recorded dot, the clearing-side classification, and a timestamped link for each clip.
