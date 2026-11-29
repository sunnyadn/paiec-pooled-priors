# How much of a benchmark does a language model know in advance?

`known_share.py` asks Claude, with the subject-prior prompt of the submission and five sample items, for the accuracy of every system already measured on a benchmark. It reports the share of the benchmark's reliable differences between systems that these estimates explain (Section 4 and Figure 1 of the report), with a 90% bootstrap interval over systems (from five systems up), and the share of pairs of systems the estimates put in the measured order. If the benchmark or its results are older than the training cutoff of Claude, Claude may know some of the results, and the share then includes this knowledge. The prompt contains no results of the benchmark unless it is one of the eight calibration benchmarks of the prompt (`data/llm/unseen_manifest/calibration_benches.json`). Live estimates see the name, provider and release date of each system; the cached estimates behind Figure 1 also saw its harness and reasoning effort.

```bash
python tools/known_share.py --items items.json --systems systems.csv --responses responses.csv --out estimates.csv
```

- `items.json` is a JSON list of item texts from the benchmark. The first five are shown, each cut to 600 characters.
- `systems.csv` has one row per system with the columns `name` and `accuracy` (from 0 to 1), and optionally `provider`, `release_date` and `n_items`.
- `responses.csv` is optional and has the columns `name`, `item` and `correct` (0 or 1). It gives a split-half reliability of the accuracies. Without it the reliability comes from `n_items`, and without either it is set to 1. The share is then not corrected for reliability, and it is too high if the true reliability is below 1.
- `--backend cli` (the default) calls the Claude Code CLI, and `--backend api` uses `ANTHROPIC_API_KEY`. `--estimates` reuses an earlier `--out` file instead of asking again, and `--workers` sets how many calls run at once (4 by default).

The calibration examples of the prompt come from `submission/anchors.json`, which `src/make_anchors.py` rebuilds from the gated measurement-db. Without that file the script still runs, with a warning, and its estimates differ from the report's. Figure 1 of the report uses the seven new benchmarks with at least 25 systems that have a release date before March 2026 (month-only dates count; systems without a date are left out), with the cached estimates of `data/forecasts/forecasts.csv` (sets `new` and `new_rest`). To reuse those estimates, write a CSV with the columns `name` and `estimate` for one benchmark and pass it with `--estimates`. Below about 25 systems the share for a single benchmark is unstable, and the script warns.
