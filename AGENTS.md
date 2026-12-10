# Instructions for AI agents

This file is for a language model working in this repository, or answering questions about it. `README.md` is the human introduction,
`docs/RESEARCH.md` is the background reading, and `llms.txt` is an index of everything.

## What this project is

`vixscan` tests one trading idea and scans one kind of option chain.

- **The idea:** short VIX futures after a volatility spike, once the futures curve slopes upward again. The rules are fixed in `config.yaml`.
- **The scanner:** reads a saved VIX option chain, looks for quotes that break model-free pricing bounds, and lists put spreads that fit a $50
  risk budget.

It is a measuring instrument. It is built to find out whether the idea has an edge, and so far the development period (2007–2014) says it does
not: 9 trades, mean net return +0.02%, none of the 8 pass criteria met. When someone asks whether the strategy works, say that plainly.

## Setup and verification

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[spy,linting,testing]'
.venv/bin/python -m pytest      # 124 tests, about 7 seconds
.venv/bin/ruff check .
.venv/bin/mypy
```

All three must pass before a change is finished. Tests that need real data skip when `data/` has not been built; they do not fail.

`data/` and `out/` are not in git. A fresh clone has no market data until someone runs `fetch`.

## Commands

| Command | What it does | Touches the network |
|---|---|---|
| `python -m vixscan fetch [--refresh] [--no-spy]` | downloads raw files into `data/raw/` with a SHA-256 manifest | yes |
| `python -m vixscan build` | cleans raw files, writes the Parquet files, curve and signals; computes no returns | no |
| `python -m vixscan run --period dev` | backtests and evaluates 2007–2014, writes `out/dev/` | no |
| `python -m vixscan all` | `build`, then `run --period dev` | no |
| `python -m vixscan status` | prints where the signal state machine stands on the latest session | no |
| `python -m vixscan scan --chain FILE [--asof DATE] [--all-expiries]` | scans a saved option chain, writes `out/scan/` | no |
| `python -m vixscan run --period holdout --unlock-holdout --reason "..."` | the one-time holdout run; see below | no |

Every command exits 1 with a one-line reason on bad data, a locked holdout or a bad config. `--config PATH` goes before the subcommand.

## Rules that are not negotiable

Each of these protects the validity of the test. Breaking one does not cause an error you can fix afterwards; it quietly makes the result
worthless.

1. **Do not run the holdout.** Never pass `--unlock-holdout`, never construct `backtest.Unlock` outside tests, and never call
   `evaluate(..., "holdout", unlock)` unless the human in the conversation asks for the holdout run in so many words. It is meant to happen
   once, by their decision. A request to "run the backtest", "check the results" or "see if it works" means the development period.
2. **Do not work around the lock.** All prices used for P&L pass through `backtest.Market`, which refuses to load holdout dates without a token.
   Do not read `data/futures.parquet` directly to compute returns on 2015 or later, and do not write a helper that does.
3. **Do not tune on results.** The grid in `config.yaml` is a fragility check. Never recommend a grid setting because it scored better, and
   never change the primary rule in response to a holdout result. Changing `config.yaml` changes its digest, which makes it a new trial.
4. **Do not edit the logs.** `runs/log.jsonl` and `runs/holdout_log.jsonl` are append-only records of every run, including the bad ones. Never
   delete, rewrite or trim them.
5. **Do not fill or repair data.** A missing session, a missing settle or a suspect print must stop the build with `DataError`. No forward-fill,
   no interpolation, no back-adjusted continuous series. A bad print is handled by a human listing it in `config.yaml` under `data.bad_prints`
   after looking at it.
6. **Do not modify raw files.** `data/raw/` holds downloads byte for byte, checked against `manifest.json` on every build.
7. **Do not download option chains.** Cboe's site terms prohibit automated pulls of its delayed quote tables. `scan` reads a file the user
   saved. Do not add a chain downloader, and do not fetch one on the user's behalf.
8. **Do not present output as advice.** `status` reports what the rules say; `scan` reports candidates from delayed quotes. Neither is a
   recommendation to trade, and the development-period evidence does not support acting on the signal.

## Answering questions

- **"Is there a signal right now?"** Run `status` and report the state (`idle`, `armed`, `pending`, `open`) with its dates. Add that this is
  the rule's state, and what the development period showed.
- **"Does it work?"** Read `out/dev/results.json` or run `all`. Report the 8 criteria and the comparison with the upward-curve benchmark. Say
  that the holdout has or has not been run; `runs/holdout_log.jsonl` exists only if it has.
- **"Are there mispriced options?"** The user must supply a chain file. Run `scan`, then report the warnings first. A chain saved after hours,
  or one where no quote carries a size, produces findings that vanish at the open.
- **"Why did the build fail?"** The `DataError` message names the file, date and contract. Report it. Do not make it pass by loosening a check.
- **Numbers.** Quote them from the output files, not from memory or from this document. The figures in `README.md` describe one run on one date.

## Where things are

| Path | Contents |
|---|---|
| `config.yaml` | every rule, threshold, cost and period; no values are hard-coded elsewhere |
| `vixscan/fetch.py` | downloads, hashing, the manifest |
| `vixscan/clean.py` | parsing and validation of raw files |
| `vixscan/sessions.py` | exchange calendar and the VX expiry rule |
| `vixscan/curve.py` | F1, F2, `inverted`, `upward` per session |
| `vixscan/spike_signal.py` | the state machine: arm, signal, entry, exit |
| `vixscan/backtest.py` | fills, P&L, worst loss, the holdout lock |
| `vixscan/evaluate.py` | benchmarks, bootstrap, grid, the 8 criteria, run logging |
| `vixscan/black76.py`, `chain.py`, `scanner.py` | option pricing, chain loading, bound checks, put spreads |
| `vixscan/viz.py`, `report.py` | matplotlib charts and the HTML reports |
| `test/` | `unittest` classes run by pytest; `test/helpers.py` builds synthetic markets |
| `runs/` | the run logs |

## Definitions

Use these exactly. They are the spec's, and the README records how each ambiguous phrase was read.

- **F1:** nearest monthly contract with at least 5 sessions to settlement. **F2:** the next one.
- **Inverted:** F1 > F2. **Upward:** F2 > F1 and F1 > VIX close.
- **Arm:** VIX close ≥ 25 and ≥ 1.5× the median of the prior 252 sessions, with the curve inverted.
- **Signal:** upward for 2 closes in a row while armed. **Entry:** short at the next session's settle.
- **Contract traded:** nearest monthly with at least 35 calendar days to settlement at entry.
- **Exit:** the settle 15 sessions after entry, or the session after the curve inverts, whichever comes first. No stop-loss.
- **Net P&L:** 100 × (entry − exit) − $12. **Return:** net / (100 × entry).

## Changing the code

- **Style** follows tinygrad: 2-space indent, lines up to 150 columns, no autoformatter, type hints with no space after the colon
  (`def f(x:int) -> str`), one-line bodies where they read well. Do not run `black` or `ruff format`.
- **Comments:** default to none. Write one only when the reason is not visible in the code. No section banners, no design notes in source.
- **Errors:** `DataError` for bad input data, `HoldoutLocked` for the lock, `ValueError` for bad config or arguments, `assert` for invariants
  that would mean a bug.
- **`vixscan/helpers.py`** imports nothing else from the package.
- **Tests** are `unittest.TestCase` classes. A change to signal, fill or P&L logic needs a test with numbers worked out by hand.
- **Charts** use `matplotlib.figure.Figure` directly, never `pyplot`, with the palette in `viz.THEMES`. One y-axis per chart.
- **Dependencies:** numpy, pandas, scipy, pyarrow, pyyaml, matplotlib, exchange_calendars. Do not add one without being asked.
- **Commits:** only when asked. No AI attribution in commit messages or anywhere else in the repository.
