# Pooled Priors (PAIEC 2026)

Submission, simulator and cached model outputs for the Predictive AI Evaluation Competition. Technical report: `report/main.pdf`. Final Codabench submission: 1017682.

Before an AI system has answered anything on a new benchmark, we ask a language model how often that system answers questions like these. The estimate is as accurate as four of the system's own answers on the main public benchmarks, and eight on 44 newer benchmarks that no part of development touched. It becomes a Beta prior inside a predictor that pools revealed labels across models and calibrates per-item difficulty ratings on the fly.

## Reproduce the tables, no API key (some need the gated measurement-db)

```bash
uv sync && source .venv/bin/activate   # the locked versions in uv.lock (numpy 2.0.2, pandas 2.3.3); without uv: pip install numpy pandas pyarrow scipy huggingface_hub matplotlib
python dl.py                      # public measurement-db -> data/mdb (gated: request access on Hugging Face first)
python src/assemble.py            # binary-response benchmarks -> data/long.parquet
python src/rate_prep.py           # item files for the 12 simulation benchmarks (ids in data/llm/item_ids.json)
python src/prior_eval_build.py    # the 87 training pairs for the subject-prior evaluation
python src/prior_eval_build_all.py # every named public pair (765) for Table 1's top rows
python src/make_anchors.py        # the eight calibration examples -> submission/anchors.json
python src/disjoint_prep.py       # item files for the benchmarks used in no development step (ids in data/llm/item_ids_disjoint.json)
python dl_extra.py                # the 44 further benchmarks of Table 1 (middle block) and Figure 2 -> data/mdb_extra
python src/prior_extra_build.py   # their pairs and true accuracies; then python src/score_forecasts.py prints Table 1 (middle block)
python src/sim_extra_build.py     # their simulated draws; then python src/sim_extra.py ARM SEED for ARM in prior, noprior, laplace, empirical_mean and SEED in 5, 6, 7
python reproduce.py               # all tables, from cached model outputs and the simulation logs in data/
python reproduce.py --rerun       # rerun every simulation first (JOBS=4 parallel jobs by default, several hours on a laptop), no API key
```

`--rerun` needs no API key on any platform. The simulated draws are replayed from `data/draws/` (benchmark, subject, item and row identifiers only, no responses), the subject priors from `data/llm/prior_cache.jsonl`, and `dl.py` pins the measurement-db revision the rows refer to. Three of these jobs, replayed on Linux from the same `data/long.parquet`, matched the macOS logs to within 0.00004 per draw. A checksum of the ordered table (`data/draws/long_parquet.sha256`) stops the replay if a table rebuilt by `dl.py` and `src/assemble.py` differs; a full rebuild from a fresh clone was run on Linux (Python 3.12, pandas 3.1) on 10 November 2026: every build file matched the originals (accuracies of the further benchmarks to the last floating-point digit under the locked versions), `--rerun` reproduced Tables 2 and 5 of the report exactly, and the scripts for the 44 further benchmarks reproduced Table 1 (middle block) and the Figure 2 comparison. The pooling simulations of Tables 5-6 (`src/sim_pp.py`) use no subject prior and draw afresh, so they match the logs up to sampling.

measurement-db is gated, so this repository ships item and subject identifiers, never item text or per-model results, and the scripts above rebuild them once access is granted. Language-model outputs are cached by item or pair: subject-prior estimates in `data/llm/prior_eval_*.json` and `data/llm/prior_cache.jsonl`, item ratings in `data/llm/api_haiku/` and `data/llm/batches_opus/`. `data/llm/prior_estimates.csv` lists the Opus, Sonnet and Haiku accuracy estimates for all 87 training pairs. `data/forecasts/forecasts.csv` gathers every accuracy forecast of the report in one table, 757 pairs from the main evaluation, 400 from the new benchmarks and the other 357 eligible pairs of those benchmarks (estimated after the competition), and `src/score_forecasts.py` scores it or any other forecaster on the same pairs (`data/forecasts/README.md`). The online tables need the Codabench scoring logs of the listed runs (`src/online_table.py`), which are private to the submitting team, so `reproduce.py` skips them when `data/online/` is absent.

| Report | Source |
|---|---|
| Table 1 (first and last blocks), Tables 3 and 4, recall tests: subject prior | `reproduce.py` from `data/llm/prior_eval_*.json` (estimates made with `src/prior_eval_deployed.py`; all 765 public pairs in `data/llm/prior_estimates_all.csv`). The true accuracies come from measurement-db, so the scores need access. |
| Table 1 (middle block) and Figure 2: the 44 newer benchmarks | forecasts in `data/forecasts/forecasts.csv` (`set = new`), scored by `src/score_forecasts.py`; simulations by `src/sim_extra_build.py` and `src/sim_extra.py` on the draws in `data/llm/extra/sim/`. Both need measurement-db, and the per-pair outputs are not shipped. Figure 2 (`report/fig_gap.py`) plots the per-budget means of those runs; its true-accuracy line comes from the same loop with each pair's true accuracy as the prior. These 44 benchmarks are in the same measurement-db revision as the others (the report calls them newer, which is inaccurate). Our first download fetched only the 102 benchmarks that come first alphabetically, and these were fetched after the final submission, for the evaluation in Table 1 (middle block) and Figure 2. `dl_extra.py` downloads them. |
| Table 2: the submitted predictor with each language-model part switched off | `reproduce.py` from the logs in `data/ablate/` (`src/sim_sh.py`, subject priors replayed from `data/llm/prior_cache.jsonl`) |
| Table 2 caption, labels counted out of 31 | `tools/sim_acq31.py` (logs in `data/acq31/`) |
| Table 5 (Appendix B) and the four-subject result | `reproduce.py` from the logs in `data/disjoint/` and `data/multi/` (`src/sim_sh.py` with `ITEMS=data/llm/items_disjoint.json` or `NSUBS=4`) |
| Figure 1, Section 6 and Table 6: online runs | the Codabench scoring logs of the listed runs (`src/online_table.py`, `src/online_pairs.py`). They are private to the submitting team and not released, so `reproduce.py` skips this part when `data/online/` is absent. With the logs it prints the distinct-pair result of Section 6 (39 pairs, B0 0.199, lower on 33). |
| Table 7: variants that did not help | descriptions only; the exploratory scripts are in `src/explore/` |

Checks on systems released after a predictor's training data (Section 7 of the report) need the API or the Claude Code CLI and the gated measurement-db: `src/prior_eval_unseen.py` with `src/prior_unseen_analysis.py` and `src/prior_unseen_control.py` (Claude Opus 4.5; frozen pair lists and hashes in `data/llm/unseen_manifest/`), and `src/prior_eval_chibench.py` (the deployed prior on CHI-Bench). Their outputs contain true accuracies and are not shipped. Before the CHI-Bench run, one engineering probe of the CLI route was made on one target (Kimi K3); the reported analysis uses the fresh results of the full run, not a choice between the two.

Item ratings were produced by `src/rate_prep.py` (prompts) with `src/rate_api.py` (Haiku) and `src/run_rate_opus.sh` (Opus). `src/explore/` holds the exploratory scripts behind the dropped variants of Table 8. No table depends on them.

## How much of a benchmark a language model knows in advance

`tools/known_share.py` measures, for any benchmark with measured systems, the share of its reliable differences between systems that the subject prior anticipates before the benchmark is run. Usage and input formats are in `tools/README_known_share.md`.

## The submission

`submission/model.py` (predictor) and `submission/labeling.py` (acquisition). `model.py` is the predictor of Codabench submission 1017682 (named v26 in the logs), except that it loads the calibration examples from `anchors.json` instead of carrying them inline. `anchors.json` holds item text from the gated measurement-db, so it is not in this repository: a fresh clone runs the predictor without the calibration examples (it prints a warning) until `src/make_anchors.py` has rebuilt them. The rebuilt file is identical to the eight examples inside submission 1017682. `model_v5.py` and `model_v6.py` are the earlier pooled predictors in the simulation tables. Python standard library and NumPy only. No parameters are fitted to the training responses; the prior's calibration examples and constants and the simulation-tuned settings are listed in Section 3 of the report.

- Without an API key the language-model terms are skipped and the pooled predictor runs on its own.
- With `llm_config.json` next to `model.py` (see `submission/llm_config.example.json`), it asks Claude Opus 5.5 for each subject's accuracy (once per subject and benchmark) and each item's difficulty. Subject-prior calls fall back to Claude Sonnet 5.5 and then Claude Haiku 5.5 when Opus gives no number. Results are cached on disk so the platform's worker processes share them, calls retry on rate limits, and per-process caps limit logical calls (150 prior calls, 300 item ratings). These are not dollar limits: checkpoints restart workers, each worker has its own allowance, retries can add HTTP attempts, and token use varies. Do not assume $10–15 covers a run.

Build the Codabench zip with `tools/make_zip.sh submission/model.py KEYFILE NAME` and check it with `check_submission_zip.py --static-only` from `aims-foundations/paiec_baseline`.

## Disclosures

Training data: public measurement-db only, for development, simulation and the eight calibration examples; no parameters are fitted to it. Pretrained models: Claude Opus 5.5 via the Anthropic API for subject priors and item ratings, with Claude Sonnet 5.5 and Claude Haiku 5.5 as fallbacks. Development used LLM coding assistants (Claude Code, Codex).
