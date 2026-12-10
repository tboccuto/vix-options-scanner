# Research notes

Collected on 9 December 2026 before the library was written. Each claim carries how far it was checked:

- **[P]** the paper or its abstract was read at the linked source
- **[S]** a secondary review says so
- **[NV]** not verified at a source; treat as a lead, not a fact

Numbers tagged [P] from long papers were extracted by machine. Check them against the tables before quoting them anywhere that matters.

## The short answer

No published study tests this exact rule on VIX futures. The nearest evidence:

- One conditional result in Simon & Campasano supports it: shorts entered with VIX above 21 did about three times better than shorts below 21.
- Cheng's work supports waiting after a shock, and warns that the futures basis had weakened as a predictor by 2019.
- A practitioner test of nearly the same rule on VSTOXX has eight observations.

The unconditional short-volatility drift is large, so "it made money" proves little. The question is whether the spike condition adds anything to
"the curve is upward", and the development period here says it did not.

## The trade in the literature

**Simon & Campasano, "The VIX Futures Basis: Evidence and Trading Strategies"** [P, two working-paper versions; journal citation NV]

- Signal: daily roll = (front future − VIX) / business days to settlement, nearest contract with at least 10 business days left. Short above
  +0.10, long below −0.10.
- 2012 version, 5-day hold, about $60 costs per trade: 82 shorts averaging $539 hedged. Shorts with VIX above 21 averaged $976 (43 trades) against
  $305 below 21.
- 2013 version, exit when the roll falls under 0.05 or after 9 days, about $140 costs: 62 shorts averaging $792. Randomly entered shorts earned
  $243 in the second half of the sample, which shows how high the drift bar is.
- Decay: the authors say it stayed profitable [P]; CXO says about half the profit came in 2008 and little since mid-2010 [S]; Quantpedia reports
  slightly negative out-of-sample performance [S].
- https://www.efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2013-Reading/papers/EFMA2013_0164_fullpaper.pdf
- https://www.cxoadvisory.com/volatility-effects/timing-and-hedging-the-roll-return-for-vix-futures/

**Cheng (2019), "The VIX Premium", RFS 32(1)** [P]

- Premium = futures price − an ARMA(2,2) forecast of VIX at expiry. March 2004 to November 2015.
- Always short: Sharpe 0.57, maximum drawdown −55%. Short only when the premium is positive: Sharpe 0.87, drawdown −26%.
- 2020 follow-up: the premium and the basis correlate at about 0.8, but the basis "had weakened as a statistical predictor" by the end of 2019.
  After risk shocks, premiums correct "about a month after".
- 2018 note: the estimated profit from shorting turned negative in late January 2018, before 5 February.
- https://www.jbs.cam.ac.uk/wp-content/uploads/2020/08/2020-cheng-volatility-markets-underreact-to-covid19.pdf
- Data and code: https://github.com/inghawcheng/vixpremium

**Simon (2017), J. Futures Markets 37(2)** [P abstract, S for numbers]

- The same roll trigger traded with VIX options, January 2007 to March 2014. Puts bought in contango returned +6.8% to +11% gross over 5 days
  against +0.7% to +2% for random puts. Many variants are unprofitable at full bid-ask spreads.
- https://cxoadvisory.com/volatility-effects/exploiting-vix-futures-predictability-with-vix-options

**Others**

- Eraker & Wu (2017, JFE): the constant-maturity one-month futures position lost about 30% a year over 2006–2013 [P abstract]. This is the drift.
- Johnson (2017, JFQA): the slope of the VIX term structure predicts returns of volatility assets [P abstract; magnitudes NV].
- Lochstoer & Muir (2022, J. Finance): underreaction to volatility shocks, then delayed overreaction [search snippet].
- Fassas & Hourvouliades (2019): the contango slope carries no significant signal for the S&P; the negative slope does [P].
- Van Tassel (NY Fed SR 953): VIX futures deviate from option-implied bounds, more in stress, and the gaps predict futures returns [P abstract].
  https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr953.pdf

## After a spike

- **VSTOXX, Rhoads for Eurex, April 2020** [S]: enter on the first contango day after more than 10 days of backwardation. Eight observations, no
  costs. Short future held 15 days: 5 of 8 wins, +14.5 points in total, mostly October 2011, worst −2.5.
  https://www.eurex.com/ec-en/find/news/EQDerivatives-VSTOXX-Backwardation-Streaks-and-Short-Volatility-Trades--1947980
- **Mean reversion, OptionMetrics** [S]: with VIX at 30 or more, it was lower 10 sessions later 71% of the time. Selling above 24.89 for 10 days,
  VIX kept rising in about 20% of 155 cases, and the longest adverse run was 212 days in 2008. https://optionmetrics.com/?p=3442
- **5 February 2018** [P, BIS]: VIX rose about 20 points and XIV lost 84%. https://www.bis.org/publ/qtrpdf/r_qt1803t.htm
- **5 August 2024** [P, SEC DERA]: spot VIX printed above 65 before the open while front futures stayed below 35, driven by out-of-the-money put
  quotes. A spot-based signal needs closing prices. https://www.sec.gov/files/dera-vix-working-paper-2504.pdf

## Testing with 15 to 40 trades

- **Random entry** [P, Simon & Campasano]: controls for the drift in the sample. It does not control for the volatility level at entry, for trades
  clustering, or for how many rules were tried.
- **Deflated Sharpe ratio** [P, Bailey & López de Prado 2014]: needs the number of independent trials and the spread of their Sharpe ratios.
  https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf
- **Harvey & Liu (2015)** [P]: the haircut for multiple testing is nonlinear and hits marginal results hardest.
  https://people.duke.edu/~charvey/Research/Published_Papers/P120_Backtesting.PDF

### Suggested by the research and not built

The spec fixed the benchmarks and criteria, so these were left out. Adding any of them after seeing holdout results would be a new trial.

| Idea | Why it matters |
|---|---|
| Random entry matched on VIX level | the direct test of "post-spike" against "high VIX plus upward curve" |
| Deflated Sharpe ratio over the logged runs | `runs/log.jsonl` already records every trial needed for it |
| Bootstrap by spike episode | trades from one episode are not independent |
| S&P-hedged variant | Simon & Campasano's hedged shorts had better Sortino ratios |
| Sub-periods: before 2012, 2012–2017, 2018 on | the plain basis signal is reported to decay |

## VIX options

**What they are** [P, Cboe specifications]

- European, cash-settled, $100 multiplier. Settlement is a Special Opening Quotation (VRO) on a Wednesday morning, built from opening trades in
  SPX options. Never compare an expiring series with spot VIX.
- Monthly (VIX) and weekly (VIXW) expirations. Strikes every $0.50 below 15, $1 below 200.
- Tick 0.01 below $3 and 0.05 above for VIX; 0.01 throughout for VIXW.
- https://www.cboe.com/tradable_products/vix/vix_options/specifications/

**The underlying is the future** [P]

- Cboe's margin text: "The price of the VIX futures contract with a corresponding expiration will be used".
- Eraker & Yang: VIX options do not satisfy put-call parity against the index, and do against the same-maturity future, so Black (1976) applies.
  http://eraker.marginalq.com/erakerYangJF21.pdf
- Weekly futures settlement prices look like placeholders (several weeks showing one identical value on 8 December 2026). The mechanism is [NV].
  The scanner backs the forward out of parity instead.

**Checks that need no model**, written for buying at the ask and selling at the bid, with D the discount factor. Parity is sourced above; the
others are standard derivations.

- Vertical: a lower-strike call asked below a higher-strike call's bid; the mirror for puts.
- Vertical width: C_bid(K1) − C_ask(K2) above D(K2 − K1).
- Butterfly: the weighted asks of the wings below the bid of the body.
- Box: the highest sellable synthetic forward across strikes above the lowest buyable one.
- Calendars are never compared. Each expiry prices a different future with no carry link between them. Cboe's margin manual treats them that
  way; an explicit academic statement is [NV].

**Quote filters** [P]

- Drop zero bids (Cboe's own VIX calculation does).
- Drop relative spreads above 0.5, very low mids and extreme implied vols (Park, https://www.federalreserve.gov/pubs/feds/2013/201354/201354pap.pdf).
- Drop fewer than six days to expiry (Mencía & Sentana).
- Futures regular hours end 15 minutes before options. Use the parity forward for same-instant comparisons.

**Returns** [P, Eraker & Yang, mid prices, 2006–2020, no costs]

- One-month calls lost 33% at the money to 60% out of the money on average. Puts were positive.
- At low strikes the bid-ask spread "often exceeds 20 implied volatility points".
- Nothing was found on strategy profitability after costs [NV].

**Costs for a one-lot spread** [P, fee pages read 9 December 2026]

- Cboe customer fee per contract: $0.10 to $0.45 depending on premium, plus about $0.012 regulatory.
- Brokers: about $0.65 a contract at IBKR Lite and Schwab; tastytrade $1.00 to open and $0 to close plus clearing and a $0.35 VIX fee.
- A two-leg spread costs roughly $2.60 to $3.90 round trip, which is 5% to 8% of a $50 debit. The config uses $0.65 a contract.

## Contract facts the code depends on

- VX expiry: the Wednesday 30 days before the third Friday of the following month, moved to the prior business day when that Wednesday or the
  Friday is a holiday [P, CFE rule 1202(b)]. Checked against every downloaded contract from 2007.
- Mini VIX futures (VXM): launched 10 August 2020, $100 multiplier, 0.05 tick [P].
- Daily settlement time moved from 4:15 pm to 4:00 pm ET around October 2020 [P].
- Cboe's site terms prohibit automated downloads of delayed quote tables [P]. Historical futures and index files are published for download.
- A short Treasury rate is available without a key from FRED (`DGS1MO`, `DTB3`) and the Treasury's daily rate CSVs [P as of the research date].
