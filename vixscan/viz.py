from __future__ import annotations
import pathlib
from typing import Any, Sequence
import numpy as np, pandas as pd
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
import matplotlib.dates as mdates
import matplotlib.ticker as mticker

# colors are assigned by job and were checked for colour-blind separation in both modes. three categorical slots is the all-pairs limit
THEMES:dict[str, dict[str, Any]] = {
  "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2", "wash": "#efefef",
            "series": ("#257de0", "#f47230", "#00b894"), "ramp": ("#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"),
            "poles": ("#ec4647", "#efefef", "#257de0")},
  "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747", "wash": "#383838",
           "series": ("#338ced", "#e76624", "#00a888"), "ramp": ("#1757ac", "#257de0", "#519ced", "#84b9f3", "#cce3fd"),
           "poles": ("#eb6263", "#383838", "#338ced")},
}
FONT = ["Helvetica Neue", "Arial", "DejaVu Sans"]
pct = mticker.FuncFormatter(lambda v, _: f"{v*100:g}%")
dollars = mticker.FuncFormatter(lambda v, _: f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}")

def _figure(title:str, subtitle:str="", size:tuple[float, float]=(9.0, 4.6), nrows:int=1, ncols:int=1, theme:str="light", **kw) -> tuple[Figure,
  np.ndarray, dict]:
  th, fig = THEMES[theme], Figure(figsize=size, dpi=150, facecolor=THEMES[theme]["surface"])
  axes = np.atleast_1d(fig.subplots(nrows, ncols, squeeze=False, **kw)).ravel()
  fig.subplots_adjust(left=0.085, right=0.955, top=0.78, bottom=0.13, hspace=0.35, wspace=0.12)
  fig.text(0.085, 0.965, title, fontsize=13, fontweight="bold", color=th["ink"], family=FONT, va="top")
  if subtitle: fig.text(0.085, 0.912, subtitle, fontsize=9, color=th["ink2"], family=FONT, va="top", wrap=True)
  for ax in axes: _style(ax, th)
  return fig, axes, th

def _style(ax:Axes, th:dict) -> None:
  ax.set_facecolor(th["surface"])
  for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
  ax.spines["bottom"].set_color(th["axis"])
  ax.grid(axis="y", color=th["grid"], linewidth=0.8)
  ax.set_axisbelow(True)
  ax.tick_params(colors=th["ink2"], labelsize=8.5, length=0)
  for lab in (*ax.get_xticklabels(), *ax.get_yticklabels()): lab.set_fontfamily(FONT)

def _legend(ax:Axes, th:dict, handles:Sequence|None=None, **kw) -> None:
  leg = ax.legend(handles=handles, frameon=False, fontsize=8.5, labelcolor=th["ink2"], prop={"family": FONT, "size": 8.5}, handlelength=1.6,
                  borderaxespad=0.2, **{"loc": "upper left", "ncols": 4, **kw})
  for t in leg.get_texts(): t.set_color(th["ink2"])

def _dates(ax:Axes) -> None:
  loc = mdates.AutoDateLocator(minticks=4, maxticks=8)
  ax.xaxis.set_major_locator(loc)
  ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))

def _spans(ax:Axes, dates:pd.Series, mask:np.ndarray, color:str, alpha:float=1.0) -> None:
  edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
  for a,b in zip(edges[::2], edges[1::2]):
    ax.axvspan(dates.iloc[a], dates.iloc[min(b, len(dates)-1)], color=color, alpha=alpha, linewidth=0, zorder=0)

def _note(ax:Axes, th:dict, x:Any, text:str, y:float=0.97) -> None:
  ax.axvline(x, color=th["ink2"], linewidth=0.8, zorder=1)
  ax.text(x, y, f" {text}", transform=ax.get_xaxis_transform(), fontsize=8, color=th["ink2"], va="top", family=FONT)

def save(fig:Figure, path:pathlib.Path|str) -> pathlib.Path:
  path = pathlib.Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, facecolor=fig.get_facecolor())
  return path

def curve_event(curve:pd.DataFrame, start:str, end:str, title:str, signals:pd.DataFrame|None=None, theme:str="light") -> Figure:
  c = curve[(curve.date >= start) & (curve.date <= end)].reset_index(drop=True)
  fig, (ax,), th = _figure(title, "Daily VIX close and settles of the two front monthly futures. Shaded: front future above the second (inverted).",
                           theme=theme)
  _spans(ax, c.date, c.inverted.to_numpy(), th["wash"])
  for col, name, color in (("vix", "VIX close", th["series"][0]), ("f1_settle", "F1 settle", th["series"][1]),
                           ("f2_settle", "F2 settle", th["series"][2])):
    ax.plot(c.date, c[col], color=color, linewidth=2, label=name, solid_capstyle="round", solid_joinstyle="round")
  if signals is not None:
    for d in signals.signal_date[(signals.signal_date >= start) & (signals.signal_date <= end)]: _note(ax, th, d, "signal")
  _dates(ax)
  ax.set_ylabel("index points", fontsize=8.5, color=th["ink2"], family=FONT)
  _legend(ax, th, [*ax.get_legend_handles_labels()[0], Patch(color=th["wash"], label="curve inverted")], loc="lower left", bbox_to_anchor=(0, 1.01))
  return fig

def term_structure(fut:pd.DataFrame, dates:Sequence[str], title:str, theme:str="light") -> Figure:
  fig, (ax,), th = _figure(title, "Settle of each listed monthly contract against calendar days to its final settlement, one line per session.",
                           theme=theme)
  assert len(dates) <= len(th["ramp"]), "one line per ramp step at most"
  for d, color in zip(dates, th["ramp"][-len(dates):]):
    g = fut[(fut.date == pd.Timestamp(d)) & ~fut.is_final].sort_values("expiry")
    x = (g.expiry - g.date).dt.days
    ax.plot(x, g.settle, color=color, linewidth=2, marker="o", markersize=5.5, markeredgecolor=th["surface"], markeredgewidth=1.2, label=str(d))
  ax.set_xlabel("calendar days to final settlement", fontsize=8.5, color=th["ink2"], family=FONT)
  ax.set_ylabel("index points", fontsize=8.5, color=th["ink2"], family=FONT)
  _legend(ax, th, loc="lower left", bbox_to_anchor=(0, 1.01), ncols=5)
  return fig

def signal_timeline(days:pd.DataFrame, subtitle:str, holdout_start=None, theme:str="light") -> Figure:
  fig, (ax,), th = _figure("VIX close with armed periods and signals", f"{subtitle} Log scale.", size=(9.0, 4.2), theme=theme)
  _spans(ax, days.date, (days.state == "armed").to_numpy(), th["series"][0], alpha=0.14)
  ax.plot(days.date, days.vix, color=th["series"][0], linewidth=1.3)
  sig = days[days.signal]
  ax.plot(sig.date, sig.vix, linestyle="none", marker="o", markersize=7, color=th["series"][1], markeredgecolor=th["surface"], markeredgewidth=1.4,
          zorder=3)
  ax.set_yscale("log")
  ax.yaxis.set_major_locator(mticker.FixedLocator([10, 15, 20, 30, 40, 60, 80]))
  ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
  ax.yaxis.set_minor_locator(mticker.NullLocator())
  if holdout_start is not None and days.date.max() >= pd.Timestamp(holdout_start): _note(ax, th, pd.Timestamp(holdout_start), "holdout starts")
  _dates(ax)
  handles = [Line2D([], [], color=th["series"][0], linewidth=1.3, label="VIX close"), Patch(color=th["series"][0], alpha=0.14, label="armed"),
             Line2D([], [], linestyle="none", marker="o", color=th["series"][1], markersize=6, label=f"signal ({len(sig)})")]
  _legend(ax, th, handles, loc="lower left", bbox_to_anchor=(0, 1.01))
  return fig

def trade_pnl(trades:pd.DataFrame, title:str="Net P&L and worst in-trade loss per trade", theme:str="light") -> Figure:
  fig, (ax,), th = _figure(title, "One Mini VIX contract short per signal, after costs. The dot is the largest loss seen while the trade was open.",
                           theme=theme)
  x = np.arange(len(trades))
  ax.bar(x, trades.net, width=min(0.5, 0.024*max(len(trades), 1)), color=th["series"][0], edgecolor=th["surface"], linewidth=1.2, label="net P&L")
  ax.plot(x, -trades.worst_loss, linestyle="none", marker="o", markersize=6.5, color=th["series"][1], markeredgecolor=th["surface"],
          markeredgewidth=1.4, label="worst loss while open")
  ax.axhline(0, color=th["axis"], linewidth=1)
  ax.set_xticks(x, [f"{d:%b %y}" for d in trades.entry_date], rotation=45 if len(trades) > 12 else 0, ha="right" if len(trades) > 12 else "center")
  ax.yaxis.set_major_formatter(dollars)
  ax.spines["bottom"].set_visible(False)
  _legend(ax, th, loc="lower left", bbox_to_anchor=(0, 1.01))
  return fig

def equity(trades:pd.DataFrame, name:str, upward:pd.DataFrame|None=None, theme:str="light") -> Figure:
  fig, (ax,), th = _figure("Cumulative net P&L by exit date", "One Mini VIX contract short per trade, after costs.", size=(9.0, 4.0), theme=theme)
  for df, label, color in ((trades, name, th["series"][0]), (upward, "plain upward curve", th["series"][1])):
    if df is None or not len(df): continue
    ax.step(df.exit_date, df.net.cumsum(), where="post", color=color, linewidth=2, label=label)
    ax.annotate(f"{label} {dollars(df.net.sum(), 0)}", (df.exit_date.iloc[-1], df.net.sum()), xytext=(6, 0), textcoords="offset points", fontsize=8,
                color=th["ink2"], va="center", family=FONT)
  ax.axhline(0, color=th["axis"], linewidth=1)
  ax.yaxis.set_major_formatter(dollars)
  fig.subplots_adjust(right=0.78)
  _dates(ax)
  return fig

def mean_distribution(values:np.ndarray, actual:float|None, marks:dict[str, float], title:str, subtitle:str, theme:str="light") -> Figure:
  fig, (ax,), th = _figure(title, subtitle, size=(9.0, 4.0), theme=theme)
  v = values[~np.isnan(values)]
  if len(v): ax.hist(v, bins=60, color=th["series"][0], edgecolor=th["surface"], linewidth=0.8)
  for i, (name, x) in enumerate({**marks, **({"signal": actual} if actual is not None and actual == actual else {})}.items()):
    ax.axvline(x, color=th["ink"] if name == "signal" else th["ink2"], linewidth=1.6 if name == "signal" else 1.0)
    ax.text(x, 0.97-0.1*i, f"  {name} {x*100:+.2f}%  ", transform=ax.get_xaxis_transform(), fontsize=8.5, color=th["ink"], va="top",
            ha="right" if i%2 else "left", family=FONT, bbox={"facecolor": th["surface"], "edgecolor": "none", "alpha": 0.85, "pad": 1.5})
  ax.xaxis.set_major_formatter(pct)
  ax.set_xlabel("mean net return per trade", fontsize=8.5, color=th["ink2"], family=FONT)
  ax.set_ylabel("simulations", fontsize=8.5, color=th["ink2"], family=FONT)
  return fig

# axes are the grid's parameter names: the first runs across, the second down, a third makes one panel per value
def grid_heatmap(grid:pd.DataFrame, axes:Sequence[str], primary:dict, labels:dict[str, str], theme:str="light") -> Figure:
  xs, ys, panel = axes[0], axes[1] if len(axes) > 1 else None, axes[2] if len(axes) > 2 else None
  panels = sorted(grid[panel].unique()) if panel else [None]
  fig, figaxes, th = _figure("Mean net return per trade across the sensitivity grid",
                             "Each cell is one setting, with its trade count below the mean. The outlined cell is the primary rule. "
                             "A fragility check, never a way to pick settings.", size=(9.0, 3.9), ncols=len(panels), sharey=True, theme=theme)
  fig.subplots_adjust(top=0.74, bottom=0.14)
  lim = max(float(np.nanmax(np.abs(grid["mean"]))) if grid["mean"].notna().any() else 0.0, 1e-9)
  cmap, norm = LinearSegmentedColormap.from_list("poles", th["poles"]).with_extremes(bad=th["surface"]), TwoSlopeNorm(0.0, -lim, lim)
  for ax, value in zip(figaxes, panels):
    g = (grid if panel is None else grid[grid[panel] == value]).assign(_row=lambda d: d[ys] if ys else "")
    m, n = g.pivot(index="_row", columns=xs, values="mean"), g.pivot(index="_row", columns=xs, values="n")
    ax.imshow(np.ma.masked_invalid(m.to_numpy()), cmap=cmap, norm=norm, aspect="auto")
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    for (i, j), val in np.ndenumerate(m.to_numpy()):
      strong = val == val and abs(val) > 0.55*lim
      label = "no trades" if val != val else f"{val*100:+.2f}%\nn={int(n.to_numpy()[i, j])}"
      ax.text(j, i, label, ha="center", va="center", fontsize=8.5, family=FONT, color="#ffffff" if strong else th["ink"])
      if {xs: m.columns[j], **({ys: m.index[i]} if ys else {}), **({panel: value} if panel else {})} == primary:
        ax.add_patch(Rectangle((j-0.47, i-0.47), 0.94, 0.94, fill=False, edgecolor=th["ink"], linewidth=1.6))
    ax.set_xticks(range(len(m.columns)), [f"{c:g}" for c in m.columns])
    ax.set_yticks(range(len(m.index)), [f"{i:g}" if ys else "" for i in m.index])
    if panel: ax.set_title(f"{labels.get(panel, panel)}: {value:g}", fontsize=9, color=th["ink2"], family=FONT, loc="left")
    ax.set_xlabel(labels.get(xs, xs), fontsize=8.5, color=th["ink2"], family=FONT)
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-0.5, len(m.columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(m.index)), minor=True)
    ax.grid(which="minor", color=th["surface"], linewidth=2)
    ax.tick_params(which="minor", length=0)
  if ys: figaxes[0].set_ylabel(labels.get(ys, ys), fontsize=8.5, color=th["ink2"], family=FONT)
  return fig

# one of a strategy's own per-session series, with the sessions it signalled on
def series_timeline(days:pd.DataFrame, column:str, title:str, theme:str="light") -> Figure:
  fig, (ax,), th = _figure(title, "Dots mark the sessions a signal fired on.", size=(9.0, 4.2), theme=theme)
  ax.axhline(0.0, color=th["axis"], linewidth=1)
  ax.plot(days.date, days[column], color=th["series"][0], linewidth=1.2)
  sig = days[days.signal]
  ax.plot(sig.date, sig[column], linestyle="none", marker="o", markersize=4.5, color=th["series"][1], markeredgecolor=th["surface"],
          markeredgewidth=1.0, zorder=3)
  _dates(ax)
  handles = [Line2D([], [], color=th["series"][0], linewidth=1.2, label=column.replace("_", " ")),
             Line2D([], [], linestyle="none", marker="o", color=th["series"][1], markersize=5, label=f"signal ({len(sig)})")]
  _legend(ax, th, handles, loc="lower left", bbox_to_anchor=(0, 1.01))
  return fig

def spy_scatter(trades:pd.DataFrame, reg:dict, theme:str="light") -> Figure:
  fitted = reg.get("alpha") == reg.get("alpha")
  note = f"Intercept {reg['alpha']*100:+.2f}% per trade, slope {reg['beta']:.2f}, {reg['n']} trades." if fitted else "Too few trades to fit a line."
  fig, (ax,), th = _figure("Trade return against SPY return over the same sessions", note, size=(6.4, 4.6), theme=theme)
  fig.subplots_adjust(left=0.12)
  d = trades[["ret", "spy_ret"]].dropna()
  ax.axhline(0, color=th["axis"], linewidth=1)
  ax.axvline(0, color=th["axis"], linewidth=1)
  if len(d) and reg.get("alpha") == reg.get("alpha"):
    xs = np.array([d.spy_ret.min(), d.spy_ret.max()])
    ax.plot(xs, reg["alpha"] + reg["beta"]*xs, color=th["ink2"], linewidth=1.2)
  ax.plot(d.spy_ret, d.ret, linestyle="none", marker="o", markersize=7.5, color=th["series"][0], markeredgecolor=th["surface"], markeredgewidth=1.4)
  ax.xaxis.set_major_formatter(pct)
  ax.yaxis.set_major_formatter(pct)
  ax.set_xlabel("SPY total return, entry to exit", fontsize=8.5, color=th["ink2"], family=FONT)
  ax.set_ylabel("net return on the short future", fontsize=8.5, color=th["ink2"], family=FONT)
  return fig

def smile_chart(sm:pd.DataFrame, root:str, expiry:pd.Timestamp, theme:str="light") -> Figure:
  g = sm[(sm.root == root) & (sm.expiry == expiry)].sort_values("strike")
  fig, (ax,), th = _figure(f"{root} {expiry:%d %b %Y} implied volatility by strike",
                           "Black-76 on the parity-implied forward. Out-of-the-money options only. "
                           "Bars span bid to ask, the line is the fitted smile.", theme=theme)
  if not len(g): return fig
  ax.vlines(g.strike, g.iv_bid, g.iv_ask, color=th["axis"], linewidth=1.4)
  ax.plot(g.strike, g.iv_fit, color=th["ink2"], linewidth=1.2, label="fit")
  for right, name, color in (("P", "puts, mid", th["series"][0]), ("C", "calls, mid", th["series"][1])):
    s = g[g.right == right]
    ax.plot(s.strike, s.iv_mid, linestyle="none", marker="o", markersize=5.5, color=color, markeredgecolor=th["surface"], markeredgewidth=1.0,
            label=name)
  _note(ax, th, g.forward.iloc[0], f"forward {g.forward.iloc[0]:.2f}", y=0.08)
  ax.yaxis.set_major_formatter(pct)
  ax.set_xlabel("strike", fontsize=8.5, color=th["ink2"], family=FONT)
  ax.set_xscale("log")
  ticks = (10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200)
  ax.xaxis.set_major_locator(mticker.FixedLocator([k for k in ticks if g.strike.min() <= k <= g.strike.max()]))
  ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
  ax.xaxis.set_minor_locator(mticker.NullLocator())
  _legend(ax, th, loc="lower left", bbox_to_anchor=(0, 1.01))
  return fig

def forward_chart(fwd:pd.DataFrame, theme:str="light") -> Figure:
  fig, (ax,), th = _figure("Option-implied forward against the futures settle, by expiry",
                           "Dot: put-call parity forward at mid. Bar: the forward you can sell or buy synthetically at the quoted bid and ask. "
                           "A bar that excludes the future is a quote to re-check, not free money.", theme=theme)
  f = fwd.sort_values("expiry").reset_index(drop=True)
  x = np.arange(len(f))
  ax.vlines(x, f.lo, f.hi, color=th["axis"], linewidth=3, capstyle="round")
  ax.plot(x, f.forward, linestyle="none", marker="o", markersize=7, color=th["series"][0], markeredgecolor=th["surface"], markeredgewidth=1.4,
          label="parity forward")
  if f.future.notna().any():
    ax.plot(x, f.future, linestyle="none", marker="D", markersize=6, color=th["series"][1], markeredgecolor=th["surface"], markeredgewidth=1.2,
            label="futures settle")
  ax.set_xticks(x, [f"{e:%d %b}\n{r}" for e,r in zip(f.expiry, f.root)])
  ax.set_ylabel("index points", fontsize=8.5, color=th["ink2"], family=FONT)
  _legend(ax, th, [*ax.get_legend_handles_labels()[0], Line2D([], [], color=th["axis"], linewidth=3, label="executable range")], loc="lower left",
          bbox_to_anchor=(0, 1.01))
  return fig

def spread_payoff(k_long:float, k_short:float, debit:float, forward:float, multiplier:float, fees:float, label:str, theme:str="light") -> Figure:
  fig, (ax,), th = _figure(f"Put spread payoff at settlement: long {k_long:g}, short {k_short:g}",
                           f"{label}. One spread, after ${fees:.2f} of fees to open and close.", size=(7.4, 4.2), theme=theme)
  fig.subplots_adjust(left=0.11)
  x = np.linspace(min(k_short, forward)-3, max(k_long, forward)+3, 400)
  pnl = (np.clip(k_long-x, 0, k_long-k_short) - debit)*multiplier - fees
  ax.axhline(0, color=th["axis"], linewidth=1)
  ax.plot(x, pnl, color=th["series"][0], linewidth=2)
  ax.fill_between(x, pnl, 0, color=th["series"][0], alpha=0.10, linewidth=0)
  _note(ax, th, forward, f"forward {forward:.2f}")
  _note(ax, th, k_long-debit-fees/multiplier, f"breakeven {k_long-debit-fees/multiplier:.2f}", y=0.86)
  ax.annotate(f"max gain {dollars(pnl.max(), 0)}", (x[0], pnl.max()), xytext=(4, 6), textcoords="offset points", fontsize=8.5, color=th["ink"],
              family=FONT)
  ax.annotate(f"max loss {dollars(pnl.min(), 0)}", (x[-1], pnl.min()), xytext=(-4, 6), textcoords="offset points", fontsize=8.5, color=th["ink"],
              ha="right", family=FONT)
  ax.yaxis.set_major_formatter(dollars)
  ax.set_xlabel("VIX settlement value at expiry", fontsize=8.5, color=th["ink2"], family=FONT)
  return fig
