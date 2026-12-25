# Eventline Forecast

Predict the **next hour** of demand from a real series of hourly Seoul bike rentals or a synthetic purchase stream. Both use the same Python ridge model, point-in-time features, naive baselines, [rolling backtest](#rolling-origin-backtest) and [HTTP service](#forecast-service). The synthetic stream also exercises the Rust delivery replay. No external packages, API key or hosted service are required.

On the **synthetic** [286 held-out hours](example/metrics.json), mean absolute error was **4.57 units/hour** for ridge regression and **8.57** for the previous-day, same-hour baseline. The calendar features reflect the [generator's](ingest/synthetic.rs) afternoon peak and weekday effect. The real series below is a separate experiment, not a combination of the two scores.

On nine months of **real** hourly rentals, refitting before each month, ridge averaged **201.78 rentals/hour** of error against **219.05** for simply repeating the previous hour. It lost one of the nine months, and its 90% intervals covered **87.9%** of hours.

## Real hourly series: Seoul bike rentals

Source: Easwaramoorthy, S. (2020), *Seoul Bike Sharing Demand*, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand), [DOI 10.24432/C5F62R](https://doi.org/10.24432/C5F62R), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This adapter selects the date, hour and rental count, converts Seoul time to UTC, and derives daily partitions and lag features. Weather, holidays, service flags and future counts are not inputs. Raw and derived data stay in ignored `out/seoul/`. The [adapter](forecast/seoul.py) verifies the archive SHA-256 `139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4` on every run.

```powershell
python -B -S -m forecast.seoul
python -B -S -m forecast.seoul --date 2018-11-01
python -B -S -m forecast predict out/seoul/events.csv out/seoul/model-v1.json 1540998000
```

The first command downloads the archive once, rebuilds all 365 local-date partitions and evaluates the model. `--date` replaces only that day's partition; run without it to regenerate the combined model and scores. The November 1 backfill and full rerun reproduced the same partition, replay, model, held-out rows and metrics bytes.

| Chronological evaluation | Result |
|---|---:|
| Coverage (Seoul local time, end exclusive) | Dec 1, 2017 to Dec 1, 2018: 8,760 hours |
| Training labels final at Nov 1, 2018 00:00 KST | 8,015 |
| Held-out origins, Nov 1 through Nov 30, one-hour horizon | 720 |
| Ridge MAE, rentals/hour | **172.38** |
| Previous day, same hour MAE, rentals/hour | **283.19** |

These are observed rental counts, not unconstrained demand. The 295 reported zero hours are retained; they coincide with the source's non-functioning hours. The existing model uses UTC calendar features, fixed ridge penalty 1, and no holdout tuning. One city's historical month and an assumed reporting schedule do not establish live forecast accuracy.

**Ingestion contract.** The CSV must contain unique column names and the three required columns. Every selected KST date must have all 24 integer hours (0–23), each with an unsigned integer count below 2³². Identical `(date, hour, count)` repeats collapse. Out-of-order rows, including earlier dates encountered later in the file, are counted and sorted into their occurrence partition. A conflicting count, bad field, missing hour, or stale final hour writes an explanation to `quarantine.jsonl` and fails the backfill before replacing partitions. A schema or archive-checksum mismatch stops before row processing. Freshness here means the greatest valid observation reaches the last hour of the **requested archive range**, not today's date. Partitions replace atomically per date; use one backfill writer.

**Availability assumption.** UCI does not provide original arrival timestamps. The backtest treats each hourly total as observable at hour close, never earlier: a nonzero aggregate is encoded at the last second of its hour with receipt one second later. The existing mature-label rule adds its conservative one-second margin after close; the terminal snapshot is one second past the last close. A zero is omitted from the sparse replay only after the partition contract proves the source supplied that hour. Missing hours never become zeros. This tests historical, as-of forecasting under that assumption, not live late-delivery behavior.

## Rolling-origin backtest

`train` scores one split. `backtest` repeats it on consecutive blocks, fitting a new model for each:

```text
| training labels ... | calibration hours | scored block |
                      ^ training cutoff    ^ block start: everything used so far was final by now
```

Nothing received after the training cutoff can reach that block's model, and nothing received after the block start can reach its interval; a [test](tests/test_backtest.py) inflates every later fact and checks both. Training data grows from block to block. All forecasts, including the baselines, use only units received by the hour they are issued. If any hour of a block has no data a week earlier, that block's previous-week score is `null`: not a zero, and not an average over the remaining hours.

### Seoul: nine 30-day blocks

```bash
python -B -S -m forecast backtest out/seoul/events.csv out/seoul --folds 9 --step-hours 720 --calibration-hours 672
```

MAE and interval width are in rentals/hour. 15:00 UTC is midnight in Seoul. Intervals are 90% nominal.

| Block start (UTC) | Training hours | Test hours | Ridge MAE | Previous hour | Previous day | Previous week | Ridge loses to | Coverage | Mean width |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 2018-03-05 15:00 | 1,583 | 720 | 138.36 | 160.57 | 185.78 | 216.14 | none | 90.8% | 606.6 |
| 2018-04-04 15:00 | 2,303 | 720 | 210.56 | 201.37 | 388.75 | 410.38 | previous hour | 74.7% | 667.4 |
| 2018-05-04 15:00 | 3,023 | 720 | 236.14 | 240.56 | 466.36 | 456.15 | none | 91.2% | 1696.7 |
| 2018-06-03 15:00 | 3,743 | 720 | 248.75 | 283.72 | 462.59 | 390.79 | none | 92.8% | 1799.9 |
| 2018-07-03 15:00 | 4,463 | 720 | 198.32 | 246.41 | 216.68 | 269.90 | none | 96.7% | 1250.9 |
| 2018-08-02 15:00 | 5,183 | 720 | 173.78 | 212.75 | 275.97 | 274.32 | none | 85.0% | 637.6 |
| 2018-09-01 15:00 | 5,903 | 720 | 221.96 | 230.36 | 468.82 | 537.38 | none | 81.5% | 848.1 |
| 2018-10-01 15:00 | 6,623 | 720 | 215.56 | 221.88 | 408.71 | 388.38 | none | 90.4% | 1485.6 |
| 2018-10-31 15:00 | 7,343 | 720 | 172.58 | 173.87 | 283.19 | 366.30 | none | 87.8% | 720.6 |
| All blocks |  | 6,480 | 201.78 | 219.05 | 350.76 | 367.75 | none | 87.9% | 1079.3 |

The block layout was fixed before the first run. The previous-hour baseline was added after it, because at a one-hour horizon it is the harder one to beat.

- **Ridge loses the block from April 5 (Seoul) to the previous hour.** Overall it improves on the previous hour by 8%, far less than the 42% over the previous day.
- **Months hide losing weeks.** With `--folds 38 --step-hours 168` instead, ridge loses **22 of 38** weeks to at least one baseline: 8 to the previous hour, 9 to the previous day and 8 to the previous week ([every week](example/seoul-backtest-weekly.json)). Six of the eight previous-hour weeks include days when the service was closed. Ridge has no closure input, and its 24-hour averages keep forecasting rentals through a closure.
- **Holding out calibration data cost little here.** The last block is the published November above, trained 28 days earlier: 172.58 against 172.38.

### Interval coverage

An interval is the forecast plus or minus `q × s(t)`, cut at zero. `s(t)` is the error to expect: one unit, plus the model's average training error at that hour of the day as a share of demand, times mean demand over the last 24 hours. `q` is the k-th smallest ratio of absolute error to `s(t)` over the n calibration hours, with k = ceil((n + 1) × 0.9). This is split-conformal prediction with a scale, so rush hours and busy seasons get wider intervals.

The reports also score the simpler version, where `s(t)` is always one and every hour gets the same width:

| Seoul, nine 30-day blocks | Coverage | Worst hour of day | Worst block | Mean width |
|---|---:|---:|---:|---:|
| One width for every hour | 85.8% | 42% (18:00) | 66.0% | 825.6 |
| **Scaled by hour and demand** | **87.9%** | **81% (21:00)** | **74.7%** | 1,079.3 |

- **The overall figure hid the problem.** One width covered 42% of 18:00 hours and 49% of 09:00 hours, and 100% at 03:00. Scaling narrows that range to between 81% and 94%.
- **It costs width: 31% more on average.** One width stretched to that same average would cover 91.8% overall, but still only 56% at its worst hour.
- **It still falls short of 90%.** The usual guarantee needs calibration and future errors to be exchangeable, and hourly demand drifts with the season. The worst block (April) was calibrated in March, before demand rose. The measured column is the only evidence.
- **I chose the scale after seeing the one-width result on these same blocks**, and tried no other form. Treat its Seoul figures as development results, not as a fresh test.

On the synthetic stream, whose errors vary little by hour, scaling changes little: 90.9% at a mean width of 21.0, against 91.8% at 20.5.

### Synthetic: four 7-day blocks

`run.sh` runs `python3 -m forecast backtest out/events.csv out` with the defaults: 7-day blocks ending where coverage ends, and 7 days of calibration. The last block has 166 hours because two labels are not final.

| Block start (UTC) | Training hours | Test hours | Ridge MAE | Previous hour | Previous day | Previous week | Ridge loses to | Coverage | Mean width |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 2025-01-20 00:00 | 142 | 168 | 4.75 | 8.42 | 7.14 | 11.48 | none | 94.0% | 24.4 |
| 2025-01-27 00:00 | 310 | 168 | 3.96 | 7.85 | 6.64 | 7.30 | none | 86.9% | 18.2 |
| 2025-02-03 00:00 | 478 | 168 | 4.57 | 7.61 | 8.96 | 8.49 | none | 90.5% | 19.1 |
| 2025-02-10 00:00 | 646 | 166 | 4.94 | 9.04 | 9.52 | 10.57 | none | 92.2% | 22.4 |
| All blocks |  | 670 | 4.55 | 8.23 | 8.06 | 9.46 | none | 90.9% | 21.0 |

Late receipts weaken the previous hour here, since part of it has not arrived when the forecast is issued. Each run writes `backtest.json` and one row per scored hour to `backtest.jsonl`.

## Forecast service

```bash
python3 -m forecast serve out/events.csv out/model-v1.json --port 8080 --clock 1739750400
curl 'http://127.0.0.1:8080/forecast?at=1739750400'
```

```json
{"at": 1739750400, "baseline": {"previous_day": 23, "previous_hour": 19, "previous_week": 14}, "forecast": 21.367152929686792, "interval": {"lower": 7.526213850910203, "nominal_coverage": 0.9, "upper": 35.20809200846338}, "model_version": "sha256:1827e8a791db40a8e8ed3626cf23d158d75755bc0915958fbd03c2ac6de14273", "target_end": 1739754000}
```

| Path | Reply |
|---|---|
| `/forecast?at=UNIX_SECONDS` | The forecast for the hour starting at `at`, as it would have been issued then. `at` must be a whole UTC hour from the model's training cutoff to the end of the snapshot; anything else is a 400 with the reason. `model_version` is the SHA-256 of the model file. |
| `/healthz` | 200 while the process can answer. |
| `/readyz` | 503 once the snapshot's `observed_through` is more than `--max-staleness-s` (default 3600) behind the clock: the wall clock, `--clock` for archived data, or `?at=` for one request. |
| `/metrics` | Prometheus text: requests by route and status, a latency histogram, forecasts with and without an interval, snapshot watermark, model version. |

The service and the backtest both forecast through [`issue`](forecast/intervals.py). A [test](tests/test_serve.py) requests all 286 held-out hours over HTTP and requires exact equality with evaluation, intervals included. The service calibrates once, at startup, on the 168 hours after the model's training cutoff (`--calibration-hours`). For issue times inside that window, or if the snapshot ends before it does, `interval` is `null`. The snapshot must also cover the training hours, which set the width by hour of day.

Logs are one JSON object per line on stderr. A request that has not fully arrived within `--timeout-s` (default 5) gets a 408, even if bytes keep trickling in. SIGTERM stops accepting connections, finishes requests in progress and exits 0.

The [Dockerfile](Dockerfile) packages the service as a non-root user:

```bash
docker build -t eventline-forecast .
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/out:/data:ro" eventline-forecast --clock 1739750400
```

**Limits.** The snapshot and model are read once; restart to load new ones. There is no authentication, TLS or cap on concurrent connections, so it binds to loopback by default and needs a proxy in front for anything else. Intervals are calibrated once, at startup: their width follows recent demand, but not a model that has started to miss.

## Reproduce the synthetic stream locally

With Docker, from this directory:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/w" -w /w rust:1 bash run.sh
for file in model-v1 metrics backtest; do cmp "out/$file.json" "example/$file.json"; done
```

The second line checks that your run produced the published model, metrics and backtest byte for byte. CI does the same on every pull request, with Python 3.10 and 3.13, and builds the service image. CI does not download the Seoul data.

Without Docker:

From this directory, use Bash, a working Rust compiler (edition 2021, Rust 1.65+), and Python 3.10+. On the measured WSL Ubuntu host, Python was already present but `rustc` and a C compiler were not. The [isolated toolchain recipe](#isolated-rust-for-x86-64-wsl) covers that case. With a compiler available:

```bash
bash run.sh
```

The script unsets `GH_TOKEN` and `GITHUB_TOKEN`, compiles Rust, tests replay, generates the dataset, replays it, fits and evaluates the model, issues an unscored forecast, runs the backtest and runs the Python tests. It replaces the seven generated files under `out/`. Build and test scratch stays in `.work/`. From PowerShell on the measured machine:

```powershell
Set-Location 'C:\QuangNg14-Portfolio\eventline-forecast'
Remove-Item Env:GH_TOKEN,Env:GITHUB_TOKEN -ErrorAction SilentlyContinue
wsl -d Ubuntu --exec env -i PATH=/usr/bin:/bin LANG=C.UTF-8 /bin/bash run.sh
```

Use the stages separately after building, from the project root:

```bash
unset GH_TOKEN GITHUB_TOKEN
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
.work/build/ingest generate out/deliveries.csv
.work/build/ingest replay out/deliveries.csv out/events.csv
python3 -m forecast train out/events.csv 1738713600 out
python3 -m forecast predict out/events.csv out/model-v1.json 1738713600
python3 -m forecast predict out/events.csv out/model-v1.json 1739750400
```

The last two commands issue forecasts at the first held-out origin and at the end of observation. `example/model-v1.json` is a copy of the measured model and can be substituted for `out/model-v1.json`. See [the measured run](example/README.md) for results, checksums, test names and file inventory.

## What was known when?

All timestamps are integer UTC Unix seconds. The first line of either dataset declares the window instead of inferring coverage from the last purchase:

```text
eventline-v1,occurrence_start,occurrence_end,max_lateness_s,observed_through
event_id,occurred_at,available_at,units
```

These are two header lines: the first contains **numeric values** in the file. The input is deliberately restricted, unquoted comma-separated ASCII, not general-purpose CSV. `occurred_at` assigns demand to an hour. `available_at` is the time that delivery was first observable, **not** its shuffled row position. The generator covers `[start,end)` continuously, emits all deliveries through the inclusive snapshot time and guarantees first receipt within two hours of occurrence. Some hours deliberately have no demand. Coverage is a producer promise; no replay can detect an event the producer silently lost.

| At issue time `t` (a whole UTC hour) | Rule |
|---|---|
| History | Only prior occurrence hours and first receipts `<= t`. An event occurring exactly at `t` belongs to the target, even if already received. |
| Features | Units in hour `t-1h`, mean hourly units over the previous 6 and 24 hours, units in hour `t-24h`, UTC hour, hours after noon, weekend indicator. Require 24 hours of history. |
| Target | Total units with occurrence in `[t,t+1h)`. Label only if the whole hour is covered **and** `t+1h+max_lateness <= label_as_of <= observed_through`. Only then can an empty target be zero. |
| Training | Labels must be final by the training cutoff; features still use each row's own issue time, not the cutoff. Ridge uses raw feature units, fixed penalty 1, centered columns, an unpenalized intercept and a nonnegative forecast. |
| Evaluation | Freeze the fitted model. Advance the issue time one hour per row, allowing newly arrived history. Compare its MAE with the previous day's same-hour units known at that identical origin. No tuning or random split. The backtest applies the same rules to each block. |
| Serving | `predict` loads the schema, horizon, feature order, weights and training cutoff. It calls the same `History.features` and `Model.forecast` used in evaluation. It rejects backdating and can predict at the observation boundary without looking up a label. |

**Training-time leakage:** [`Model.fit`](forecast/model.py) computes features at each training hour, not at the later cutoff used to finalize labels. The [receipt-boundary test](tests/test_forecast.py) checks those lag and rolling values by hand: a past-hour event received one second after the forecast cannot count yet, and a target-hour event cannot enter history.

**Inference parity:** The [CLI parity test](tests/test_pipeline.py) reloads the saved model and compares its forecasts with all 286 held-out rows. It also checks the CLI output at the first, middle, and last held-out hours. A separate test changes later receipts and confirms that an earlier forecast stays fixed.

Rust trims fields, normalizes ASCII identifiers to lowercase and unsigned decimal fields to integers. For repeated IDs, occurrence and units must agree; earliest delivery wins. Conflicting facts fail the replay before it writes a result. A canonical replay sorts by first receipt, occurrence and ID. Input order, identical redelivery and later retries do not change it.

## Isolated Rust for x86-64 WSL

Skip this if `rustc` already works. Otherwise, from the project root in **x86-64 Ubuntu Bash**, the following downloads two pinned archives from the official Rust distribution and checks their SHA-256 hashes **before** extraction. The bundled linker and musl target avoid installing a system linker or C development packages. No installer, `sudo`, shell profile or package cache is involved. Only this setup needs network access.

```bash
(
  set -euo pipefail
  unset GH_TOKEN GITHUB_TOKEN
  mkdir -p .work/tc
  cd .work
  host=rustc-1.85.1-x86_64-unknown-linux-gnu.tar.xz
  std=rust-std-1.85.1-x86_64-unknown-linux-musl.tar.xz
  base=https://static.rust-lang.org/dist/2025-03-18
  for file in "$host" "$std"; do
    curl -q --fail --show-error --silent --proto '=https' --max-time 240 \
      "$base/$file" -o "$file"
  done
  printf '%s  %s\n' \
    92a5c532b9e87912190128704e0d65825912e3b08a6ee9203c4068d6d1df62c4 "$host" \
    a2a99b60e86214a836e53396f3a0716a48724902b9dd8c69f146897efc76691e "$std" | sha256sum -c -
  tar -xJf "$host" --strip-components=2 -C tc --wildcards '*/rustc/bin' '*/rustc/lib'
  tar -xJf "$std" --strip-components=2 -C tc --wildcards '*/rust-std-x86_64-unknown-linux-musl/lib'
  tc/bin/rustc --version
)
```

Run `bash run.sh`, then remove the project-local `.work/` directory when finished. Python can still serve forecasts from `out/` without Rust.
