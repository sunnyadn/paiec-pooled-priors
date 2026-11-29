# Pooled Priors (PAIEC 2026)

Submission, simulator and cached model outputs for the Predictive AI Evaluation Competition. Technical report: `report/main.pdf`. Final Codabench submission: 1017682.

Before we see any graded answer of an AI system on a benchmark, we ask a language model how often that system answers questions like these. On the competition benchmarks, the estimate is about as accurate as four of the system's own graded answers (90% interval 0 to 10), and on 44 new benchmarks that no part of development touched, about as accurate as eight. On seven public benchmarks not used in development, each with at least 25 systems and all older than the training cutoff of the model, these estimates explain 50 to 89% of the differences in accuracy between systems, with the measured accuracies corrected for their reliability. On eight benchmarks released after the cutoff, estimates without sample questions order systems little better than their release dates. The estimate becomes a Beta prior inside a predictor that pools revealed labels across models and calibrates per-item difficulty ratings on the fly.

## Reproduce the tables, no API key (some need the gated measurement-db)

```bash
uv sync && source .venv/bin/activate   # the locked versions in uv.lock (numpy 2.0.2, pandas 2.3.3); without uv: pip install numpy pandas pyarrow scipy huggingface_hub matplotlib
python dl.py                      # public measurement-db -> data/mdb (gated: request access on Hugging Face first)
python src/assemble.py            # binary-response benchmarks -> data/long.parquet
python src/rate_prep.py           # item files for the 12 simulation benchmarks (ids in data/llm/item_ids.json)
python src/prior_eval_build.py    # the 87 training pairs for the subject-prior evaluation
python src/prior_eval_build_all.py # every named public pair (765) for Table 6
python src/make_anchors.py        # the eight calibration examples -> submission/anchors.json
python src/disjoint_prep.py       # item files for the benchmarks used in no development step (ids in data/llm/item_ids_disjoint.json)
python dl_extra.py                # the 49 new benchmarks (Figures 1, 3b and 6a) -> data/mdb_extra
python src/prior_extra_build.py   # their cases and true accuracies; then python src/prior_extra_analysis.py gives Figure 3b
python src/sim_extra_build.py     # their simulated draws; then python src/sim_extra.py ARM SEED for ARM in prior, noprior, laplace, empirical_mean and SEED in 5, 6, 7
python reproduce.py               # Tables 1 and 7 from the simulation logs in data/ (Table 6 also needs measurement-db)
python reproduce.py --rerun       # rerun the competition simulations first (not those of the 44 new benchmarks) (JOBS=4 parallel jobs by default, several hours on a laptop), no API key
```

`--rerun` needs no model API key, but it needs access to the gated measurement-db and a POSIX shell (Linux or macOS). The simulated draws are replayed from `data/draws/` (benchmark, subject, item and row identifiers only, no responses), the subject priors from `data/llm/prior_cache.jsonl`, and `dl.py` pins the measurement-db revision the rows refer to. Three of these jobs, replayed on Linux from the same `data/long.parquet`, matched the macOS logs to within 0.00004 per draw. A checksum of the ordered table (`data/draws/long_parquet.sha256`) stops the replay if a table rebuilt by `dl.py` and `src/assemble.py` differs; a full rebuild from a fresh clone was run on Linux (Python 3.12, pandas 3.1) on 10 November 2026: every build file matched the originals (accuracies of the further benchmarks to the last floating-point digit), `--rerun` reproduced the ablation and held-out simulations of the report (Tables 1 and 7) exactly, and the scripts for the 44 new benchmarks reproduced Figure 3b and the two simulated starts of Figure 6a (the true-accuracy start is not in `src/sim_extra.py`). The pooling simulations of `src/sim_pp.py` use no subject prior and draw afresh, so they match the logs up to sampling.

measurement-db is gated, so this repository ships item and subject identifiers, never item text or per-model results, and the scripts above rebuild them once access is granted. Language-model outputs are cached by item or pair: subject-prior estimates in `data/llm/prior_eval_*.json` and `data/llm/prior_cache.jsonl`, item ratings in `data/llm/api_haiku/` and `data/llm/batches_opus/`. `data/llm/prior_estimates.csv` lists the Opus, Sonnet and Haiku accuracy estimates for all 87 training pairs. `data/forecasts/forecasts.csv` gathers the 1,514 accuracy forecasts of Claude with the deployed prompt in one table: 757 cases from the 32 competition benchmarks, 400 from 44 new benchmarks and the other 357 eligible cases of the 49 new benchmarks (estimated after the competition). The GPT and Gemini forecasts of Figure 4a are not in it; `src/score_forecasts.py` scores it or any other forecaster on the same 677 cases (`data/forecasts/README.md`). The online tables need the Codabench scoring logs of the listed runs (`src/online_table.py`), which are private to the submitting team, so `reproduce.py` skips them when `data/online/` is absent.

| Report | Source |
|---|---|
| Figure 1 and Section 4 (share known in advance) | The estimates are released in `data/forecasts/forecasts.csv` (`set = new` and `new_rest`). `tools/known_share.py` computes the share from per-benchmark input files (format and the selection rule of Figure 1 in `tools/README_known_share.md`). The true accuracies and the split-half reliability need measurement-db, and the release has no script that builds these input files. |
| Figure 3 and Table 6 (error of the accuracy estimate, worth in answers) | `reproduce.py` from `data/llm/prior_eval_*.json` and `src/score_forecasts.py` on `data/forecasts/forecasts.csv` (competition estimates made with `src/prior_eval_deployed.py`, new-benchmark estimates with `src/prior_eval_extra.py`). The true accuracies come from measurement-db, so the scores need access. `dl_extra.py`, `src/prior_extra_build.py` and `src/prior_extra_analysis.py` give the 44 new benchmarks of Figure 3b, with the number of answers the estimate is worth (`src/prior_extra_analysis.py` needs the gated build output `data/llm/extra/data_pred.json`). |
| Table 1 (the submitted predictor with each language-model part switched off) | `reproduce.py` from the logs in `data/ablate/` (`src/sim_sh.py`, subject priors replayed from `data/llm/prior_cache.jsonl`) |
| Figure 6a (error by graded answers on the 44 new benchmarks) | `src/sim_extra_build.py` and `src/sim_extra.py` on the draws in `data/llm/extra/sim/`; needs measurement-db, and the per-case outputs are not shipped. The figure plots the first 30 draws (`SEED = 5`) for the arms `noprior` and `prior`. Its third line starts the same loop from each case's true accuracy; that arm is not in `src/sim_extra.py`. `report/make_figs.py` holds the plotted per-budget means. |
| Figure 6b, Section 6 and Table 8 (online runs) | the Codabench scoring logs of the listed runs (`src/online_table.py`, `src/online_pairs.py`). They are private to the submitting team and not released, so `reproduce.py` skips this part when `data/online/` is absent. With the logs it prints the pooled result of Section 6 (39 cases, B0 0.199, lower on 33) and a summary by version; Table 8 lists the single runs. |
| Table 7 (benchmarks never used in development) | `reproduce.py` from the logs in `data/disjoint/` and `data/disjoint_pb/` (`src/sim_sh.py` with `ITEMS=data/llm/items_disjoint.json`) |
| Table 9 (the other parts of the predictor) | `submission/model.py` and `submission/labeling.py` |
| Figures 4, 5 and 7, Tables 3 and 4 (ordering of systems, training cutoff, general factors, systems versus questions) | follow-up analyses made after the competition with Claude, GPT and Gemini and with the public score table of Epoch AI. Their scripts and model outputs are not in this repository; `report/make_figs.py` holds the plotted numbers. |

`report/` holds the LaTeX source of the report and `make_figs.py`, which redraws every figure from numbers written into the script and, for Figure 6b, from `report/fig_hidden_b0.json` (it needs matplotlib and the Arial font, and it overwrites the figure PDFs in `report/`).

The scripts `src/prior_eval_unseen.py`, `src/prior_unseen_analysis.py`, `src/prior_unseen_control.py` and `src/prior_eval_chibench.py` belong to checks in an earlier version of the report (systems released after a predictor's training data, and CHI-Bench). The current report does not use them. Item ratings were produced by `src/rate_prep.py` (prompts) with `src/rate_api.py` (Haiku) and `src/run_rate_opus.sh` (Opus). `src/explore/` and `tools/sim_acq31.py` hold exploratory scripts behind variants that are not in the report.

## How much of a benchmark a language model knows in advance

`tools/known_share.py` measures, for any benchmark with measured systems, the share of its reliable differences between systems that the estimates of the subject prior explain. The prompt holds no results of the benchmark unless it is one of the eight calibration benchmarks (`data/llm/unseen_manifest/calibration_benches.json`). On benchmarks released after the training cutoff of Claude, the estimates add little over the release dates of the systems (Section 7 of the report). Usage and input formats are in `tools/README_known_share.md`.

## The submission

`submission/model.py` (predictor) and `submission/labeling.py` (acquisition). `model.py` is the predictor of Codabench submission 1017682 (named v26 in the logs), except that it loads the calibration examples from `anchors.json` instead of carrying them inline. `anchors.json` holds item text from the gated measurement-db, so it is not in this repository: a fresh clone runs the predictor without the calibration examples (it prints a warning) until `src/make_anchors.py` has rebuilt them. The rebuilt file is identical to the eight examples inside submission 1017682. `model_v5.py` and `model_v6.py` are the earlier pooled predictors in the simulation tables. Python standard library and NumPy only. No parameters are fitted to the training responses; the prior's constants are in Section 3 of the report and the other settings in its Table 9; the eight calibration benchmarks are listed in `data/llm/unseen_manifest/calibration_benches.json`.

- Without an API key the language-model terms are skipped and the pooled predictor runs on its own.
- With `llm_config.json` next to `model.py` (see `submission/llm_config.example.json`), it asks Claude Opus 5.5 for each subject's accuracy (once per subject and benchmark, and again after eight sample items) and each item's difficulty. Subject-prior calls fall back to Claude Sonnet 5.5 and then Claude Haiku 5.5 when Opus gives no number. Results are cached on disk so the platform's worker processes share them, calls retry on rate limits, and per-process caps limit logical calls (150 prior calls, 300 item ratings). These are not dollar limits: checkpoints restart workers, each worker has its own allowance, retries can add HTTP attempts, and token use varies. Do not assume $10–15 covers a run.

Build the Codabench zip with `tools/make_zip.sh submission/model.py KEYFILE NAME` and check it with `check_submission_zip.py --static-only` from `aims-foundations/paiec_baseline`.

## Disclosures

Training data: public measurement-db only, for development, simulation and the eight calibration examples; no parameters are fitted to it. Pretrained models: Claude Opus 5.5 via the Anthropic API for subject priors and item ratings, with Claude Sonnet 5.5 and Claude Haiku 5.5 as fallbacks. Development used LLM coding assistants (Claude Code, Codex).
