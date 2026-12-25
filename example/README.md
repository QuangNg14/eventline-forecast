# Measured synthetic run

The fixed generator (seed 173) spans **2025-01-06 00:00 to 2025-02-17 00:00 UTC**, with the end excluded for occurrence and included for deliveries. It mixes a daily shape, weekday effect, drifting demand level, sparse zero hours and bounded receipt delays. Rust 1.85.1 on x86-64 WSL Ubuntu produced **20,477 deliveries**, **18,429 distinct events** and **2,048 retries**. Python 3.12.3 fitted one model.

| Frozen forecast, same 286 test hours | Held-out MAE (units/hour) |
|---|---:|
| Fitted ridge regression | 4.573041681331119 |
| Previous day, same hour | 8.573426573426573 |

The ridge model won this comparison. This is one synthetic series, one seed, one chronological split and one fixed horizon; it is not evidence of real-world forecasting performance. Both stages hold the small dataset in memory. The result depends on continuous coverage, immutable facts and the declared delivery guarantee.

Of 1,008 occurrence hours, 24 warm up the features. **694 training origins** run from Jan 7 00:00 through Feb 4 21:00. The next two origins have labels that are not yet final at the Feb 5 00:00 cutoff. **286 test origins** run Feb 5 00:00 through Feb 16 21:00. The last two hours of the snapshot are also not mature and are not scored.

| Issue time (UTC) | Predicted units | Seasonal | Actual units |
|---|---:|---:|---:|
| Feb 5 00:00, first held-out hour | 24.28955541333481 | 22 | 22 |
| Feb 17 00:00, next unseen hour | 21.367152929686792 | 23 | Unknown; outside coverage |

## Reproduce and inspect

From the project root, `bash run.sh` builds and runs every stage (see [prerequisites and isolated compiler](../README.md)). `out/heldout.jsonl` has one row per scored hour, including the origin, exclusive target end, both forecasts and the actual. For example, from WSL Bash:

```bash
unset GH_TOKEN GITHUB_TOKEN
python3 -B -s -m forecast predict out/events.csv example/model-v1.json 1738713600
head -n 1 out/heldout.jsonl
sha256sum out/{deliveries.csv,events.csv,model-v1.json,metrics.json,heldout.jsonl,backtest.json,backtest.jsonl}
```

| Generated file | SHA-256 on measured toolchain |
|---|---|
| `deliveries.csv` | `b47c7da239f07d59d5cefc09de3901229600a2805897842cc230eb0bf85eea5d` |
| `events.csv` | `ae598ecdd4938b1f1db809ebdfa984e1818afad0d6b34b22015ae33f2e581c1f` |
| `model-v1.json` | `1827e8a791db40a8e8ed3626cf23d158d75755bc0915958fbd03c2ac6de14273` |
| `metrics.json` | `4f17fa283303186e4909466e553657ad63df644fb32833fbea856130bb2bf0af` |
| `heldout.jsonl` | `dd0a7928c31a395977ea8705e35f866cf36f3a423ee7037994548dfea40a7711` |
| `backtest.json` | `da7570ea21dd3465ed9cdac7ce4adbf50582d2e5605eb36a869b853dfc45dc97` |
| `backtest.jsonl` | `5565c62532298951de97f067d9cc16ae6d5c63cb53b8aa6953661af699691e87` |

## Acceptance checks

`bash run.sh` compiles `ingest/main.rs` with `rustc --test`, runs the binary, and runs `python3 -m unittest discover -s tests -v` after the demo.

| Test | What it checks |
|---|---|
| `retries_keep_first_receipt_regardless_of_order` | Permutation, normalization and repeated replay produce the same canonical facts. |
| `conflicts_are_errors_in_either_order` | Changed units or occurrence for an ID is not a retry. |
| `rejects_invalid_deliveries_and_windows` | Receipt bounds, lateness, amount, schema and window violations fail. |
| `test_known_lag_and_rolling_at_receipt_boundary` | Hand-computed lag and rolling values exclude a late receipt and target-hour occurrence; the late receipt enters later. |
| `test_target_requires_coverage_and_maturity_even_if_empty` | A mature zero and an unknown target are distinct, including after the end of coverage. |
| `test_ridge_matches_hand_solved_fit` | Solver reproduces analytic slope and intercept on a three-row problem. |
| `test_cli_parity_and_mae_on_every_heldout_hour` | Reload matches training-time evaluation on all 286 rows; three separate CLI calls match exactly. Recomputes both MAEs and serves an unlabeled future hour. |
| `test_changed_future_and_late_facts_leave_fit_and_issue_unchanged` | At Feb 5 01:00, inflate every later-received fact, including two already occurred. Refit bytes, as-of features and CLI forecast are unchanged. A physically truncated snapshot gives the same fit and forecast. The changed target and next prediction differ. |
| `test_identical_rerun_and_reordered_redelivery` | Two in-place reruns match all five original outputs byte for byte. Reverse and redeliver the full input and canonical bytes still match. |
| `test_incompatible_artifact_or_backdated_issue_rejected` | Reject incompatible version/order/horizon/weights, an impossible training cutoff and a pre-fit issue time. |
| `test_changes_after_a_cutoff_cannot_reach_that_fold` | For every block, inflate all facts received after the training cutoff: same model. After the block start: same model, interval and first forecast. An earlier change does alter the model. |
| `test_calibration_lies_between_training_and_block_and_gives_the_interval` | Recompute each interval from hours that were final between the training cutoff and the block start. |
| `test_report_is_recomputed_from_rows_that_match_the_published_split` | A block trained at the published cutoff has the published model and held-out rows. Recompute every MAE, coverage and width. |
| `test_interval_rank_clamp_and_issue_time_by_hand` | Known errors 1 to 19 give a half-width of 18; zero floor; no interval before calibration ends; too few hours fail. |
| `test_interval_follows_the_hour_and_recent_demand_by_hand` | A model that misses only at 06:00 gets a wide interval at 06:00 and a narrow one at 05:00. Doubling demand widens it. A snapshot without the training hours is refused. |
| `test_missing_week_is_not_scored_and_a_losing_fold_says_so` | One hour without a week of history makes the block's score null. A weekly pattern makes ridge lose and the report names the winner. |
| `test_impossible_layouts_are_rejected` | Bad fold, step, calibration, coverage and start options fail without output files. |
| `test_readme_tables_are_the_published_reports` | The README tables are rendered from the JSON files here. |
| `test_every_heldout_hour_matches_evaluation` | All 286 hours over HTTP equal the evaluation rows, and intervals equal the backtest's. |
| `test_invalid_requests_are_explained_and_counted` | 400, 404 and 405 replies, exact Prometheus counts, one JSON log line per reply. |
| `test_readiness_follows_the_age_of_the_snapshot` | Ready at the staleness limit, not one second later, with `--clock` or `?at=`. Stale on the wall clock. |
| `test_a_slow_request_is_cut_off_even_if_it_keeps_sending` | A client sending one byte every 50 ms is cut off at the deadline and counted as a 408. |
| `test_sigterm_finishes_the_request_in_progress` | A half-sent request is answered after SIGTERM, new connections are refused, and the exit status is 0. |
| `test_files_that_do_not_fit_together_fail_at_startup` | A snapshot with other lateness, or one that ends before the model's cutoff, stops the service from starting. |

## File inventory

| Directory | Files |
|---|---|
| Root | `.gitattributes`, `.gitignore`, `Dockerfile`, `LICENSE`, `README.md`, `run.sh` |
| `ingest/` | `main.rs`, `replay.rs`, `synthetic.rs` |
| `forecast/` | `__init__.py`, `__main__.py`, `history.py`, `model.py`, `intervals.py`, `backtest.py`, `serve.py`, `seoul.py` |
| `tests/` | `test_forecast.py`, `test_pipeline.py`, `test_backtest.py`, `test_serve.py`, `test_seoul.py` |
| `example/` | `README.md`, `model-v1.json`, `metrics.json`, `backtest.json`, `seoul-backtest.json`, `seoul-backtest-weekly.json` |
| `out/` (ignored, reproducible) | `deliveries.csv`, `events.csv`, `heldout.jsonl`, `metrics.json`, `model-v1.json`, `backtest.json`, `backtest.jsonl` |
