# Instructions for AI agents

This file is for a language model working in this repository, or answering questions about it. `README.md` is the human introduction,
`docs/RESEARCH.md` is the background reading, and `llms.txt` is an index of everything.

## What this project is

`vixscan` tests rule-based ways to short VIX futures and scans one kind of option chain.

- **The strategies:** each is one spec file in `strategies/`, run through the same fills, costs, benchmarks, pass criteria and locked holdout.
  What they share is fixed in `config.yaml`.
- **The scanner:** reads a saved VIX option chain, looks for quotes that break model-free pricing bounds, and lists put spreads that fit a $50
  risk budget.

It is a measuring instrument. It is built to find out whether an idea has an edge, and so far no strategy has met its pass criteria on the
development period (2007–2014). When someone asks whether a strategy works, run `python -m vixscan strategies` and say plainly what it shows.

## Setup and verification

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[spy,linting,testing]'
.venv/bin/python -m pytest      # 165 tests, about 12 seconds
.venv/bin/ruff check .
.venv/bin/mypy
```

All three must pass before a change is finished. Tests that need real data skip when `data/` has not been built; they do not fail.

`data/` and `out/` are not in git. A fresh clone has no market data until someone runs `fetch`.

## Commands

| Command | What it does | Touches the network |
|---|---|---|
| `python -m vixscan fetch [--refresh] [--no-spy]` | downloads raw files into `data/raw/` with a SHA-256 manifest | yes |
| `python -m vixscan build` | cleans raw files, writes the Parquet files and the curve; computes no returns | no |
| `python -m vixscan run [--strategy NAME] [--no-report]` | backtests and evaluates 2007–2014 for one strategy or all, writes `out/<strategy>/dev/` | no |
| `python -m vixscan all` | `build`, then `run` for every strategy | no |
| `python -m vixscan strategies` | prints every spec with its latest logged result | no |
| `python -m vixscan status [--strategy NAME]` | prints where a strategy's state machine stands on the latest session | no |
| `python -m vixscan scan --chain FILE [--asof DATE] [--all-expiries]` | scans a saved option chain, writes `out/scan/` | no |
| `python -m vixscan run --strategy NAME --period holdout --unlock-holdout --reason "..."` | the one-time holdout run of one strategy; see below | no |

Every command exits 1 with a one-line reason on bad data, a locked holdout or a bad config. `--config PATH` goes before the subcommand.

## Rules that are not negotiable

Each of these protects the validity of the test. Breaking one does not cause an error you can fix afterwards; it quietly makes the result
worthless.

1. **Do not run the holdout.** Never pass `--unlock-holdout`, never construct `backtest.Unlock` outside tests, and never open a market on the
   holdout unless the human in the conversation asks for the holdout run of a named strategy in so many words. It is meant to happen once per
   strategy, by their decision. A request to "run the backtest", "check the results" or "see if it works" means the development period.
2. **Do not work around the lock.** All prices used for P&L pass through `backtest.Market`, which refuses to load holdout dates without a token.
   Do not read `data/futures.parquet` directly to compute returns on 2015 or later, and do not write a helper that does. A strategy sees prices
   only through the market it is handed.
3. **Do not tune on results.** The grid in a spec is a fragility check. Never recommend a grid setting because it scored better, and never
   edit a spec after its results are seen. A changed rule is a new spec file with a new name, committed before it is run. Changing
   `config.yaml` changes every spec's digest, which makes every one a new trial.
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

- **"Is there a signal right now?"** Run `status --strategy NAME` and report the state (`idle`, `armed`, `pending`, `open`) with its dates. Add
  that this is the rule's state, and what the development period showed.
- **"Does it work?"** Run `strategies`, or read `out/<strategy>/dev/results.json`. Report the 8 criteria and the comparison with the
  upward-curve benchmark. Say that the holdout has or has not been run; `runs/holdout_log.jsonl` exists only if one has.
- **"Which strategy is best?"** Report the table and say that ranking strategies on the development period and then trusting the winner is
  the selection bias the holdout exists to catch. The more specs are tried, the less a good development result means.
- **"Are there mispriced options?"** The user must supply a chain file. Run `scan`, then report the warnings first. A chain saved after hours,
  or one where no quote carries a size, produces findings that vanish at the open.
- **"Why did the build fail?"** The `DataError` message names the file, date and contract. Report it. Do not make it pass by loosening a check.
- **Numbers.** Quote them from the output files, not from memory or from this document. The figures in `README.md` describe one run on one date.

## Where things are

| Path | Contents |
|---|---|
| `config.yaml` | what every strategy shares: periods, data rules, contract choice, costs, evaluation settings |
| `strategies/*.yaml` | one spec per strategy: kind, parameters, grid, grid threshold; no rule values are hard-coded elsewhere |
| `vixscan/strategies/base.py` | the `Strategy` interface, the registry, spec loading, the shared state machine |
| `vixscan/strategies/post_spike.py`, `premium_sign.py` | the strategy kinds |
| `vixscan/arma.py` | ARMA fitting and forecasting for `premium_sign` |
| `vixscan/fetch.py` | downloads, hashing, the manifest |
| `vixscan/clean.py` | parsing and validation of raw files |
| `vixscan/sessions.py` | exchange calendar and the VX expiry rule |
| `vixscan/curve.py` | F1, F2, `inverted`, `upward` per session |
| `vixscan/backtest.py` | fills, P&L, worst loss, the holdout lock |
| `vixscan/evaluate.py` | benchmarks, bootstrap, grid, the 8 criteria, run logging |
| `vixscan/black76.py`, `chain.py`, `scanner.py` | option pricing, chain loading, bound checks, put spreads |
| `vixscan/viz.py`, `report.py` | matplotlib charts and the HTML reports |
| `test/` | `unittest` classes run by pytest; `test/helpers.py` builds synthetic markets |
| `runs/` | the run logs |

## Definitions

Use these exactly. The README records how each ambiguous phrase was read.

Shared by every strategy:

- **F1:** nearest monthly contract with at least 5 sessions to settlement. **F2:** the next one.
- **Inverted:** F1 > F2. **Upward:** F2 > F1 and F1 > VIX close.
- **Entry:** short at the settle of the session after the signal. One trade at a time.
- **Contract traded:** nearest monthly with at least 35 calendar days to settlement at entry.
- **Net P&L:** 100 × (entry − exit) − $12. **Return:** net / (100 × entry).

`post_spike`:

- **Arm:** VIX close ≥ 25 and ≥ 1.5× the median of the prior 252 sessions, with the curve inverted.
- **Signal:** upward for 2 closes in a row while armed.
- **Exit:** the settle 15 sessions after entry, or the session after the curve inverts, whichever comes first. No stop-loss.

`premium_sign`:

- **Premium:** a contract's settle minus the forecast of the VIX close on its settlement day, from an ARMA(2,2) fitted once on VIX closes
  from 1990 through 2003. The forecast made on a session reads closes up to that session.
- **Signal:** the premium on the contract the next entry would trade has closed above 0 for 2 sessions in a row and no trade is open.
- **Exit:** the settle 15 sessions after entry, or the session after the held contract's premium closes at or below 0, whichever comes first.

## Changing the code

- **Style** follows tinygrad: 2-space indent, lines up to 150 columns, no autoformatter, type hints with no space after the colon
  (`def f(x:int) -> str`), one-line bodies where they read well. Do not run `black` or `ruff format`.
- **Comments:** default to none. Write one only when the reason is not visible in the code. No section banners, no design notes in source.
- **Errors:** `DataError` for bad input data, `HoldoutLocked` for the lock, `ValueError` for bad config or arguments, `assert` for invariants
  that would mean a bug.
- **`vixscan/helpers.py`** imports nothing else from the package.
- **Tests** are `unittest.TestCase` classes. A change to signal, fill or P&L logic needs a test with numbers worked out by hand.
- **A new strategy** is a spec file when an existing kind can express it. A new kind is one module in `vixscan/strategies/` with a frozen
  `Params` dataclass and a `Strategy` subclass under `@register`, imported in `vixscan/strategies/__init__.py`. Signals come from
  `base.run_machine`; do not write a per-session loop. `prepare` holds everything the grid can share and reads no grid parameter.
  `test/test_strategies.py` then covers it without new test code.
- **Speed:** a market holds prices as session-by-contract arrays. Work on those arrays, fill trades in one `fill_many` call, and build a
  DataFrame only for what is written out.
- **Charts** use `matplotlib.figure.Figure` directly, never `pyplot`, with the palette in `viz.THEMES`. One y-axis per chart.
- **Dependencies:** numpy, pandas, scipy, pyarrow, pyyaml, matplotlib, exchange_calendars. Do not add one without being asked.
- **Commits:** only when asked. No AI attribution in commit messages or anywhere else in the repository.
