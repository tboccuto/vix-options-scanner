# vixscan

A testing instrument for rule-based ways to short VIX futures. Each strategy is one spec file, and every one is put through the same fills,
costs, benchmarks, pass criteria and locked holdout. It also scans a VIX option chain for quotes that break pricing bounds and for put spreads
that fit a small account.

It does not promise an edge. It is built to tell you, with as little self-deception as possible, whether there is one.

## Where things stand

| Step | State |
|---|---|
| Data downloaded, hashed, cleaned | done: 276 monthly contracts from March 2004, VIX closes from January 1990 |
| Curve built and checked by eye (2008, Feb 2018, Mar 2020) | done |
| Development period (2007–2014) | run for every strategy; `python -m vixscan strategies` prints the table |
| Holdout (2015–Nov 2026) | **never run for any strategy, locked** |

The table comes from `runs/log.jsonl`, which records every run. No strategy has met its pass criteria on the development period.

## Install

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[spy,linting,testing]'
```

## Commands

```sh
python -m vixscan fetch            # download raw files once, unchanged, with date and SHA-256 in data/raw/manifest.json
python -m vixscan all              # rebuild everything from the saved raw files and run every strategy on the development period
python -m vixscan run --strategy NAME [--no-report]
python -m vixscan strategies       # every strategy with its latest logged result
python -m vixscan status [--strategy NAME]   # where a strategy's state machine is today
python -m vixscan scan --chain FILE [--asof YYYY-MM-DD] [--all-expiries]
```

`all` is `build` followed by `run`. `build` writes `data/futures.parquet`, `vix.parquet`, `spy.parquet`, `curve.parquet` and the curve charts in
`out/curve/`, and computes no returns. `run` takes one strategy or, by default, all of them, and writes `out/<strategy>/<period>/` with
`trades.parquet`, `results.json`, the grid and `report.html`; `--no-report` skips the report and its charts, which are most of the run time.
`fetch --refresh` re-downloads files that can change and keeps every replaced copy under `data/raw/_superseded/`.

| Path | Job |
|---|---|
| `config.yaml` | what every strategy shares: periods, data rules, contract choice, costs, evaluation settings |
| `strategies/*.yaml` | one spec per strategy: its kind, parameters, sensitivity grid and grid threshold |
| `vixscan/strategies/base.py` | the strategy interface, the registry, spec loading and the state machine all strategies run on |
| `vixscan/strategies/post_spike.py` | short after a spike once the curve slopes upward |
| `vixscan/strategies/premium_sign.py` | short while the futures price is above a forecast of VIX at settlement |
| `vixscan/arma.py` | the ARMA model behind that forecast, by exact maximum likelihood |
| `vixscan/fetch.py` | download and hash raw files |
| `vixscan/clean.py` | parse, validate, rescale, write Parquet; fails loudly instead of filling |
| `vixscan/sessions.py` | exchange calendar and the VX expiry rule |
| `vixscan/curve.py` | F1, F2, inverted and upward flags per session |
| `vixscan/backtest.py` | fills, P&L, worst loss, and the holdout lock |
| `vixscan/evaluate.py` | benchmarks, bootstrap, grid, the 8 criteria, the run log |
| `vixscan/black76.py`, `chain.py`, `scanner.py` | option pricing, chain loading, bound checks and put spreads |
| `vixscan/viz.py`, `report.py` | matplotlib charts and the self-contained HTML reports |

## Strategies

| Spec | Rule |
|---|---|
| `post_spike` | Arm on a VIX close at or above 25 and 1.5 times its prior-year median with the curve inverted. Short after 2 upward closes in a row. Exit after 15 sessions or the session after the curve inverts. |
| `premium_sign` | Premium is the futures settle minus an ARMA(2,2) forecast of VIX on the settlement day, with the model fitted once on 1990–2003. Short after the premium on the contract to be traded has closed positive 2 sessions in a row. Exit after 15 sessions or the session after that contract's premium is no longer positive. |

Both enter at the next session's settle, trade the nearest monthly contract with at least 35 calendar days left, and pay $12 a round trip.
`premium_sign` follows Cheng (2019), "The VIX Premium"; `docs/RESEARCH.md` has the reference.

To add a strategy:

1. If an existing kind can express the rule, add `strategies/<name>.yaml` with different parameters. That alone is a new trial.
2. Otherwise add `vixscan/strategies/<kind>.py`: a frozen `Params` dataclass and a `Strategy` subclass under `@register` that supplies
   `prepare`, `machine`, `exits` and `benchmark`. Import it in `vixscan/strategies/__init__.py`, then add its spec file.
3. Run `python -m pytest`. `test/test_strategies.py` checks every registered kind for lookahead, overlapping trades, fill timing and a grid that
   agrees with the primary run, with no new test code.
4. Commit the spec before running it. The digest of the spec and `config.yaml` identifies the trial in the run log.

A spec is never edited after its results are seen. A changed rule is a new file with a new name.

## Running the holdout

The holdout is meant to run once per strategy, with the rules as they stand. The code enforces it:

1. Every price used for P&L comes through `backtest.Market`. Building one that reaches the holdout start without an unlock token raises
   `HoldoutLocked`.
2. The token requires a reason, and requires `config.yaml` and the strategy's spec file to be committed and unmodified in git, so the rules are
   frozen before any return exists.
3. A second run of the same spec is refused unless `--rerun` is passed. Every unlocked access is appended to `runs/holdout_log.jsonl`.
4. Every run, good or bad, including every grid point, is appended to `runs/log.jsonl`.
5. A holdout run takes exactly one strategy. There is no way to unlock them all at once.

```sh
python -m vixscan run --strategy post_spike --period holdout --unlock-holdout --reason "first and only holdout run"
```

The grid is a fragility check. Do not use it to pick a setting on the holdout.

## How the post-spike spec was read

Where the spec left room, this is what the code does. Each is a choice, and each is cheap to change before the holdout is run, not after.

| Spec text | Reading |
|---|---|
| F1 has at least 5 sessions to settlement | sessions after today, counting the settlement session itself |
| Arm needs VIX ≥ 1.5× the median of the prior 252 sessions | the median excludes today |
| Expire 60 sessions after the latest arming day | a later spike while armed restarts the count |
| Exit the session after the curve inverts | an inversion on the last held day is recorded as a time exit, the date is the same |
| Re-arm only after the trade closes | arming is allowed on the exit session itself |
| Plain upward-curve benchmark | same confirmation closes, entry, contract and exits as the signal, with the spike requirement removed |
| Random entry, same trades per calendar year | drawn per year, non-overlapping, same contract rule, exits and costs |
| Period membership | by entry date; the development run cannot see any price after its end date |
| Pre-2013 data unavailable means exploratory | derived from the curve's actual first session, not from a flag |
| Worst loss during each trade | from daily highs where the file has them, else settles; reported in dollars per mini contract |

## What the data turned out to be

Found while building, and different from what the spec assumed:

- The per-contract files carry `Settle = 0` before 20 May 2013. The archive files are required through 2013 expiries, not just before 2013. Where
  both exist they agree exactly on 3,555 rows.
- Archive prices are 10× scale before 26 March 2007 and are rescaled. The date is in `config.yaml`.
- The last row of an expired contract is the final settlement, but it is not always zeros in the other columns. The loader keys on the expiry date.
- A never-listed archive month answers HTTP 403, not 404.
- Four settles are bad prints and are listed in `config.yaml` under `data.bad_prints`. A new one fails the build until a human lists it.
- Three sessions existed for futures on exchange holidays and are listed under `data.futures_only_sessions`.
- The VIX history has no row for eight exchange sessions before 2004, four of them the days after 11 September 2001. They are listed under
  `data.vix_missing_sessions`, and a new gap fails the build.
- The expiry rule (CFE 1202(b)) reproduces every contract from 2007 on. Files are checked against it.
- The daily settle moved from 4:15 pm to 4:00 pm ET around October 2020, while the VIX close stayed at 4:15 pm. The "F1 above VIX" test compares
  prices 15 minutes apart since then.
- Mini VIX futures began in August 2020. Earlier trades are simulated at $100 a point from full-size prices.

## Still manual

- **SPY.** Adjusted closes come from yfinance, which is unofficial. The loader checks for gaps, split breaks and a sane correlation with VIX, and
  that is not a substitute for spot-checking a few dates against an official source.
- **Option chains.** Cboe's terms prohibit automated downloads of its delayed quote tables, so there is no chain downloader. Save a chain yourself,
  from Cboe's page or your broker, and pass the file. JSON in Cboe's delayed-quote shape and CSV with `expiry,right,strike,bid,ask` both load.
- **`options.rate`** in `config.yaml` is 0.04, a placeholder. Set it to the current short Treasury rate. It only affects discounting over a few
  weeks.

## The option scanner

Everything is priced off the future that settles with the option, never spot VIX. For each expiry it:

- backs a forward out of put-call parity at the three strikes nearest the money, and compares it to the futures settle (monthly expiries only;
  weekly futures settles are placeholders);
- checks bounds that hold with no model, buying at the ask and selling at the bid: vertical monotonicity, vertical width, butterfly convexity and
  box consistency. Expiries are never compared with each other, since each is a different underlying;
- fits a smile and flags a quote only when it is clear of the fit by more than its own bid-ask width and twice the fit error. This is relative
  value, not arbitrage;
- lists put spreads with the long put within two points of the forward and a debit inside the risk budget (5% of $1,000, so $50), and prices each
  against the past trades of the `post_spike` strategy: the highest debit that would have broken even, sold at the futures exit and held to expiry.

Quotes are filtered first: zero or tiny bids, crossed or locked markets, spreads wider than half the mid, and fewer than 6 days to expiry are set
aside. Every finding is a candidate to re-check against live prices. A snapshot taken after hours, like the sample in `data/chains/`, will produce
findings that vanish at the open.

## Tests

```sh
python -m pytest
ruff check . && mypy
```

The six tests the spec requires are in `test/`: no lookahead (`test_signal.py`, `test_strategies.py`, and on real data in `test_evaluate.py`),
fill timing, contract roll around holidays, three hand-calculated trades to the cent (`test_backtest.py`), the state machine, and the holdout
lock. `test_arma.py` checks the forecast model against a brute-force likelihood. The real-data tests skip when `data/` has not been built.

## Background

`docs/RESEARCH.md` records what the published work says about this trade and where it should lower your expectations.
