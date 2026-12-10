# vixscan

A testing instrument for one idea: short VIX futures after a volatility spike, once the futures curve slopes upward again. It also scans a VIX
option chain for quotes that break pricing bounds and for put spreads that fit a small account.

It does not promise an edge. It is built to tell you, with as little self-deception as possible, whether there is one.

## Where things stand

| Step | State |
|---|---|
| Data downloaded, hashed, cleaned | done: 276 monthly contracts, March 2004 to 8 December 2026 |
| Curve built and checked by eye (2008, Feb 2018, Mar 2020) | done |
| Signals counted without returns | 9 entered in 2007–2014, 22 in 2015–Nov 2026 |
| Development period (2007–2014) | run: 9 trades, mean net return +0.02%, none of the 8 criteria met |
| Holdout (2015–Nov 2026) | **never run, locked** |

The development result is weak. The plain "short whenever the curve is upward" benchmark earned +0.18% per session held against +0.002% for the
spike signal, and the signal's returns are mostly SPY beta (slope 2.0, R² 0.81). That is a debugging-period reading on 9 trades, not the decision.

## Install

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[spy,linting,testing]'
```

## Commands

```sh
python -m vixscan fetch            # download raw files once, unchanged, with date and SHA-256 in data/raw/manifest.json
python -m vixscan all              # rebuild everything from the saved raw files and run the development period
python -m vixscan status           # where the signal state machine is today
python -m vixscan scan --chain FILE [--asof YYYY-MM-DD] [--all-expiries]
```

`all` is `build` followed by `run --period dev`. `build` writes `data/futures.parquet`, `vix.parquet`, `spy.parquet`, `curve.parquet`,
`signals.parquet` and the curve charts in `out/curve/`, and computes no returns. `run` writes `out/<period>/trades.parquet`, `report.html`,
`results.json`, the grid and the figures. `fetch --refresh` re-downloads files that can change and keeps every replaced copy under
`data/raw/_superseded/`.

| Module | Job |
|---|---|
| `fetch.py` | download and hash raw files |
| `clean.py` | parse, validate, rescale, write Parquet; fails loudly instead of filling |
| `sessions.py` | exchange calendar and the VX expiry rule |
| `curve.py` | F1, F2, inverted and upward flags per session |
| `spike_signal.py` | arm, signal, entry and exit state machine |
| `backtest.py` | fills, P&L, worst loss, and the holdout lock |
| `evaluate.py` | benchmarks, bootstrap, grid, the 8 criteria, the run log |
| `black76.py`, `chain.py`, `scanner.py` | option pricing, chain loading, bound checks and put spreads |
| `viz.py`, `report.py` | matplotlib charts and the self-contained HTML reports |

## Running the holdout

The holdout is meant to run once, with the rules as they stand. The code enforces it:

1. Every price used for P&L comes through `backtest.Market`. Building one that reaches the holdout start without an unlock token raises
   `HoldoutLocked`.
2. The token requires a reason, and requires `config.yaml` to be committed and unmodified in git, so the rules are frozen before any return exists.
3. A second run with the same config is refused unless `--rerun` is passed. Every unlocked access is appended to `runs/holdout_log.jsonl`.
4. Every run, good or bad, including all 27 grid points, is appended to `runs/log.jsonl`.

```sh
git add config.yaml && git commit -m "freeze signal rules"
python -m vixscan run --period holdout --unlock-holdout --reason "first and only holdout run"
```

The grid is a fragility check. Do not use it to pick a setting on the holdout.

## How the spec was read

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
  against the past signals: the highest debit that would have broken even, sold at the futures exit and held to expiry.

Quotes are filtered first: zero or tiny bids, crossed or locked markets, spreads wider than half the mid, and fewer than 6 days to expiry are set
aside. Every finding is a candidate to re-check against live prices. A snapshot taken after hours, like the sample in `data/chains/`, will produce
findings that vanish at the open.

## Tests

```sh
python -m pytest
ruff check . && mypy
```

The six tests the spec requires are in `test/`: no lookahead (`test_signal.py`, `test_data.py`, and on real data in `test_evaluate.py`), fill
timing, contract roll around holidays, three hand-calculated trades to the cent (`test_backtest.py`), the state machine, and the holdout lock.
The real-data tests skip when `data/` has not been built.

## Background

`docs/RESEARCH.md` records what the published work says about this trade and where it should lower your expectations.
