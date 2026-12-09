"""Plots for the richer mass equations: correlations, families, offsets and dates."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from broilerseg.viz.style import SERIES, to_display, weight_factor, weight_unit


def plot_correlation_matrix(table: pd.DataFrame, method: str = "pearson", title: str | None = None,
                            log: bool = False):
    """Annotated correlation matrix of weight, volume per slice count, length, width and area."""
    d = np.log(table.where(table > 0)) if log else table
    c = d.corr(method=method)
    n = len(c)
    fig, ax = plt.subplots(figsize=(0.75 * n + 3, 0.65 * n + 2))
    im = ax.imshow(c.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_xticklabels(c.columns, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(c.index, fontsize=8)
    for i in range(n):
        for j in range(n):
            v = c.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label=f"{method} correlation")
    lvl = "events" if table.index.name == "event_id" else "frames"
    ax.set_title(title or f"Correlation matrix ({method}{', log values' if log else ''}; "
                 f"{len(table)} {lvl})")
    fig.tight_layout()
    return fig


def plot_feature_scatter(table: pd.DataFrame):
    """Scale weight against each size feature on log-log axes, with the fitted power."""
    f = weight_factor()
    u = weight_unit()
    feats = [c for c in table.columns if c not in ("weight (scale)", "weight (estimate)")]
    pick = [c for c in feats if not c.startswith("V, ")]
    vcols = [c for c in feats if c.startswith("V, ")]
    if vcols:
        pick = [vcols[0], vcols[-1]] + pick if len(vcols) > 1 else vcols + pick
    unit = {"length": "cm", "max width": "cm", "area": "cm$^2$"}
    fig, axes = plt.subplots(1, len(pick), figsize=(3.6 * len(pick), 3.6), squeeze=False)
    y = table["weight (scale)"]
    for ax, c in zip(axes.ravel(), pick, strict=False):
        x = table[c]
        ok = (x > 0) & (y > 0)
        ax.scatter(x[ok], y[ok] * f, s=14, alpha=0.7, color=SERIES["actual"])
        if ok.sum() > 2:
            k, i0 = np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)
            xs = np.linspace(x[ok].min(), x[ok].max(), 50)
            ax.plot(xs, np.exp(i0) * xs ** k * f, color=SERIES["pred"], lw=2,
                    label=f"weight ∝ x^{k:.2f}")
            r = np.corrcoef(np.log(x[ok]), np.log(y[ok]))[0, 1]
            ax.legend(fontsize=8, title=f"r(log) = {r:.3f}", title_fontsize=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis, vals in ((ax.xaxis, x[ok]), (ax.yaxis, y[ok] * f)):
            if len(vals) and vals.min() > 0:
                ticks = [float(f"{t:.2g}") for t in np.geomspace(vals.min(), vals.max(), 4)]
                axis.set_major_locator(FixedLocator(ticks))
            axis.set_minor_formatter(NullFormatter())
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel(f"{c} ({unit.get(c, 'cm$^3$')})")
        ax.set_ylabel(f"scale weight ({u})")
    fig.suptitle("Weight against each size measurement (log-log: the slope is the exponent)",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def plot_slice_effect(effect: pd.DataFrame):
    """How the number of slices changes the volume's correlation with weight and the fit error."""
    lab = [str(v) if v != "per-column" else "per\ncolumn" for v in effect.slice_count]
    x = np.arange(len(effect))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ax = axes[0]
    ax.plot(x, effect.pearson_r, "o-", color=SERIES["actual"], label="Pearson r")
    ax.plot(x, effect.spearman_rho, "s--", color=SERIES["neutral"], label="Spearman rho")
    ax.set_xticks(x)
    ax.set_xticklabels(lab)
    ax.set_xlabel("number of slices")
    ax.set_ylabel("correlation of V with weight")
    ax.legend()
    ax.set_title("Volume vs scale weight, by slice count")
    ax = axes[1]
    ax.bar(x, effect.cv_mape, color=SERIES["pred"], alpha=0.85)
    for xx, v in zip(x, effect.cv_mape, strict=False):
        ax.text(xx, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(lab)
    ax.set_xlabel("number of slices")
    ax.set_ylabel("best cross-validated MAPE (%)")
    ax.set_title("Volume equation: best error reachable with each slice count")
    fig.tight_layout()
    return fig


def plot_family_comparison(report, target: float = 10.0):
    """Cross-validated vs nested MAPE (and R^2) of the best setting of every equation family."""
    t = report.families
    has_n = "nested_mape" in t
    x = np.arange(len(t))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    wdt = 0.38 if has_n else 0.7
    ax.bar(x - (wdt / 2 if has_n else 0), t.cv_mape, wdt, color=SERIES["neutral"],
           label="leave-one-event-out (best setting; optimistic)")
    if has_n:
        ax.bar(x + wdt / 2, t.nested_mape, wdt, color=SERIES["pred"],
               label="nested CV (honest)")
        for xx, v in zip(x, t.nested_mape, strict=False):
            ax.text(xx + wdt / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(target, color=SERIES["good"], ls="--", lw=1.5, label=f"target {target:.0f}%")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f}\n(off {o:+d})" for f, o in zip(t.family, t.offset_px,
                                                              strict=False)], fontsize=8)
    ax.set_ylabel("event MAPE (%)")
    ax.legend(fontsize=8)
    ax.set_title("Which equation? (event error; lower is better)")
    ax = axes[1]
    r2 = t.nested_r2 if has_n else t.cv_r2
    ax.barh(x, r2, color=SERIES["student"])
    ax.set_yticks(x)
    ax.set_yticklabels(t.family, fontsize=8)
    ax.invert_yaxis()
    for yy, v in zip(x, r2, strict=False):
        ax.text(v, yy, f" {v:.2f}", va="center", fontsize=8)
    ax.set_xlim(min(0, float(np.nanmin(r2)) - 0.05), 1.05)
    ax.set_xlabel("R$^2$ " + ("(nested)" if has_n else "(cross-validated)"))
    ax.set_title("Explained variance")
    fig.tight_layout()
    return fig


def plot_offset_profile(report):
    """Best cross-validated MAPE at every boundary offset, per family, and the nested choices."""
    t = report.table
    fams = list(report.families.family)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    cmap = plt.get_cmap("tab10")
    for k, fam in enumerate(fams):
        g = t[t.family == fam].groupby("offset_px").cv_mape.min()
        ax.plot(g.index, g.values, "o-", ms=3, color=cmap(k % 10), label=fam,
                lw=2.5 if fam == report.model.family else 1.2)
    ax.axvline(report.model.offset_px, color="black", ls=":", lw=1)
    ax.set_xlabel("boundary offset (px; + = grow mask, - = shrink)")
    ax.set_ylabel("best cross-validated MAPE (%)")
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Effect of the boundary offset (other settings at their best)")
    ax = axes[1]
    nc = report.nested_choices
    if len(nc):
        cnt = nc.offset_px.value_counts().sort_index()
        ax.bar(cnt.index, cnt.values, color=SERIES["pred"])
        ax.set_xlabel("offset chosen (px)")
        ax.set_ylabel("held-out events")
        ax.set_title("Offset chosen in each nested fold\n(spread = offset not pinned down)")
    else:
        ax.axis("off")
    fig.tight_layout()
    return fig


def _event_frame(records: pd.DataFrame) -> pd.DataFrame:
    from broilerseg.evaluation import event_table
    from broilerseg.featuremodels import event_dates

    ev = event_table(records)
    ev["event_id"] = ev.event_id.astype(str)
    ev["date"] = ev.event_id.map(event_dates(records))
    return ev


def plot_per_event_by_date(records: pd.DataFrame, title: str = "Every weighing event",
                           max_events: int = 80):
    """Median estimate vs scale per event, ordered and labelled by recording date and time."""
    rec = to_display(records)
    ev = _event_frame(rec)
    dated = ev.date.notna().all()
    ev = ev.sort_values(["date", "event_id"] if dated else "actual_kg").reset_index(drop=True)
    if len(ev) > max_events:
        keep = np.unique(np.linspace(0, len(ev) - 1, max_events).astype(int))
        title += f" (showing {len(keep)} of {len(ev)})"
        ev = ev.iloc[keep].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(max(9, 0.42 * len(ev) + 3), 5.0))
    x = np.arange(len(ev))
    ax.bar(x - 0.2, ev.actual_kg, 0.4, color=SERIES["actual"], label="scale (median)")
    ax.bar(x + 0.2, ev.pred_kg, 0.4, color=SERIES["pred"], label="estimate (median)")
    rng = np.random.default_rng(0)
    for k, e in enumerate(ev.event_id):
        y = rec.loc[rec.event_id.astype(str) == e, "pred_kg"].dropna()
        ax.scatter(k + 0.2 + rng.uniform(-0.12, 0.12, len(y)), y, s=7, color="black", alpha=0.45)
        ax.text(k, max(ev.actual_kg[k], ev.pred_kg[k]), f"{ev.pct_error[k]:+.0f}%",
                ha="center", va="bottom", fontsize=6.5)
    if dated:
        labels = [d.strftime("%b %d\n%H:%M") for d in ev.date]
        # shade alternating days so recording days are easy to tell apart
        day = ev.date.dt.normalize()
        starts = np.flatnonzero(np.r_[True, day.to_numpy()[1:] != day.to_numpy()[:-1]])
        for i, s in enumerate(starts):
            e_ = starts[i + 1] if i + 1 < len(starts) else len(ev)
            if i % 2:
                ax.axvspan(s - 0.5, e_ - 0.5, color="grey", alpha=0.08, lw=0)
        ax.set_xlabel("recording date and time (shaded bands = alternate days)")
    else:
        labels = list(ev.event_id)
        ax.set_xlabel("event (no date found in the video names)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90 if len(ev) > 30 else 60, fontsize=6.5)
    ax.set_ylabel(weight_unit())
    ax.legend(loc="upper left")
    ax.set_title(f"{title} (dots = frames, label = % error)")
    fig.tight_layout()
    return fig


def plot_weight_over_time(records: pd.DataFrame, title: str = "Weight and error over time"):
    """Scale and estimate per event on a real time axis, and the % error over time."""
    rec = to_display(records)
    ev = _event_frame(rec).dropna(subset=["date"]).sort_values("date")
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    if ev.empty:
        axes[0].text(0.5, 0.5, "no dates found in the video names", ha="center",
                     transform=axes[0].transAxes)
        return fig
    ax = axes[0]
    ax.vlines(ev.date, ev.actual_kg, ev.pred_kg, color="grey", lw=0.8, alpha=0.6)
    ax.scatter(ev.date, ev.actual_kg, s=28, color=SERIES["actual"], label="scale (median)",
               zorder=3)
    ax.scatter(ev.date, ev.pred_kg, s=28, marker="D", color=SERIES["pred"],
               label="estimate (median)", zorder=3)
    ax.set_ylabel(f"weight ({weight_unit()})")
    ax.legend()
    ax.set_title(title)
    ax = axes[1]
    col = np.where(ev.pct_error.abs() <= 10, SERIES["good"], SERIES["bad"])
    ax.vlines(ev.date, 0, ev.pct_error, color=col, lw=1.5)
    ax.scatter(ev.date, ev.pct_error, s=16, color=col, zorder=3)
    ax.axhline(0, color="black", lw=0.8)
    for s in (-10, 10):
        ax.axhline(s, color=SERIES["good"], ls="--", lw=0.8)
    daily = ev.set_index("date").pct_error.abs().resample("D").mean().dropna()
    ax.plot(daily.index + pd.Timedelta(hours=12), daily.values, color="black", lw=1.2,
            label="daily mean |error|")
    ax.set_ylabel("error (%)")
    ax.legend(fontsize=8, loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.set_xlabel("recording date")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
