"""Plots for the two weight methods, A (area) and V (volume), and the teacher vs student."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from broilerseg.viz.overlays import blend_masks
from broilerseg.viz.style import SERIES, class_color, crop_box, fmt_weight, image_ax
from broilerseg.viz.volume import plot_cylinders_3d, plot_slices

METHOD_COLORS = {"A": "#1b9e77", "V": "#d95f02"}
METHOD_LABEL = {"A": "A (area): m = a·A^b", "V": "V (volume): m = a·V^b"}


def _events(records: pd.DataFrame) -> pd.DataFrame:
    from broilerseg.evaluation import event_table

    return event_table(records.dropna(subset=["pred_kg"]))


def event_metrics(records: pd.DataFrame) -> dict:
    """Event-level MAPE, RMSE, MAE, bias, R^2 and share within 10% (out-of-fold ``pred_kg``)."""
    ev = _events(records)
    e = (ev.pred_kg - ev.actual_kg).to_numpy(float)
    a = ev.actual_kg.to_numpy(float)
    ss = np.sum((a - a.mean()) ** 2)
    return {"events": len(ev), "mape": float(np.mean(np.abs(e / a)) * 100),
            "rmse_kg": float(np.sqrt(np.mean(e ** 2))), "mae_kg": float(np.mean(np.abs(e))),
            "bias_kg": float(np.mean(e)),
            "r2": float(1 - np.sum(e ** 2) / ss) if ss > 0 else np.nan,
            "within_10pct": float(np.mean(np.abs(e / a) <= 0.1) * 100)}


def _metrics_text(m: dict, nested: float | None = None) -> str:
    lines = [f"events  {m['events']}", f"MAPE    {m['mape']:.1f}%",
             f"RMSE    {m['rmse_kg']:.3f} kg", f"MAE     {m['mae_kg']:.3f} kg",
             f"bias    {m['bias_kg']:+.3f} kg", f"R²      {m['r2']:.2f}",
             f"≤10%    {m['within_10pct']:.0f}% of events"]
    if nested is not None and np.isfinite(nested):
        lines.append(f"nested MAPE {nested:.1f}%")
    return "\n".join(lines)


def _scatter(ax, records, color, title, nested=None):
    ev = _events(records)
    m = event_metrics(records)
    lo = float(min(ev.actual_kg.min(), ev.pred_kg.min())) * 0.92
    hi = float(max(ev.actual_kg.max(), ev.pred_kg.max())) * 1.08
    ax.plot([lo, hi], [lo, hi], color="black", lw=1)
    ax.fill_between([lo, hi], [lo * 0.9, hi * 0.9], [lo * 1.1, hi * 1.1], color="grey",
                    alpha=0.12, label="±10%")
    ax.scatter(ev.actual_kg, ev.pred_kg, s=26, color=color, alpha=0.85, edgecolor="white", lw=0.4)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("scale reading (kg)")
    ax.set_ylabel("estimate (kg, out-of-fold)")
    ax.set_title(title, fontsize=11)
    ax.text(0.03, 0.97, _metrics_text(m, nested), transform=ax.transAxes, va="top", ha="left",
            family="monospace", fontsize=8.5,
            bbox={"boxstyle": "round", "fc": "white", "ec": "0.7", "alpha": 0.9})
    ax.legend(loc="lower right", fontsize=8)
    return m


def plot_methods_accuracy(fitted_by_method: dict[str, pd.DataFrame],
                          summary: pd.DataFrame | None = None, title: str = "Weight accuracy"):
    """Estimate vs scale per event and the error distribution, one row per method.

    The metrics (event level, out-of-fold; nested MAPE from ``summary``) are
    printed inside each scatter plot.
    """
    methods = list(fitted_by_method)
    nested = ({} if summary is None or summary.empty
              else summary.set_index("method").nested_mape.to_dict())
    fig, axes = plt.subplots(len(methods), 2, figsize=(12, 5.2 * len(methods)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.1, 1]})
    for k, mth in enumerate(methods):
        rec = fitted_by_method[mth]
        col = METHOD_COLORS.get(mth, SERIES["pred"])
        _scatter(axes[k, 0], rec, col, METHOD_LABEL.get(mth, mth), nested.get(mth))
        ev = _events(rec)
        ax = axes[k, 1]
        ax.hist(ev.pct_error, bins=20, color=col, alpha=0.8)
        ax.axvline(0, color="black", lw=0.8)
        for s in (-10, 10):
            ax.axvline(s, color=SERIES["good"], ls="--", lw=1)
        ax.set_xlabel("event error (%)")
        ax.set_ylabel("events")
        ax.set_title(f"{mth}: error distribution (median {ev.pct_error.median():+.1f}%)")
    fig.suptitle(f"{title} (each event predicted by an equation that never saw it)",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def plot_teacher_student_methods(teacher: dict[str, pd.DataFrame],
                                 student: dict[str, pd.DataFrame],
                                 teacher_summary: pd.DataFrame | None = None,
                                 student_summary: pd.DataFrame | None = None,
                                 teacher_name: str = "Teacher (SAM)",
                                 student_name: str = "Student (YOLO)"):
    """2 x 2 grid (methods x teacher / student) of estimate vs scale, plus a metric summary.

    Only events present in both pipelines are used, so the comparison is like
    for like. Returns the figure and the metric table.
    """
    methods = [m for m in ("A", "V") if m in teacher and m in student]
    if not methods:
        raise ValueError("teacher and student have no method in common")
    common = None
    for d in (teacher, student):
        for m in methods:
            ids = set(d[m].dropna(subset=["pred_kg"]).event_id.astype(str))
            common = ids if common is None else common & ids
    nested = {}
    for who, summ in (("teacher", teacher_summary), ("student", student_summary)):
        if summ is not None and not summ.empty:
            for m, v in summ.set_index("method").nested_mape.items():
                nested[(who, m)] = v
    fig = plt.figure(figsize=(15, 5.2 * len(methods) + 4.2))
    gs = fig.add_gridspec(len(methods) + 1, 2, height_ratios=[5.2] * len(methods) + [4.2])
    rows = []
    for i, m in enumerate(methods):
        for j, (who, name, d) in enumerate((("teacher", teacher_name, teacher),
                                            ("student", student_name, student))):
            rec = d[m][d[m].event_id.astype(str).isin(common)]
            ax = fig.add_subplot(gs[i, j])
            met = _scatter(ax, rec, METHOD_COLORS[m] if who == "student" else SERIES["teacher"],
                           f"{name} - {METHOD_LABEL[m]}", nested.get((who, m)))
            rows.append({"pipeline": name, "method": m, **met,
                         "nested_mape": nested.get((who, m), np.nan)})
    table = pd.DataFrame(rows)
    ax = fig.add_subplot(gs[len(methods), :])
    labels = [f"{r.pipeline}\n{r.method}" for r in table.itertuples()]
    x = np.arange(len(table))
    cols = [SERIES["teacher"] if r.pipeline == teacher_name else METHOD_COLORS[r.method]
            for r in table.itertuples()]
    ax.bar(x - 0.2, table.mape, 0.4, color=cols, label="MAPE (out-of-fold, %)")
    if table.nested_mape.notna().any():
        ax.bar(x + 0.2, table.nested_mape, 0.4, color=cols, alpha=0.45, hatch="//",
               label="nested MAPE (%)")
    for xx, r in zip(x, table.itertuples(), strict=False):
        ax.text(xx - 0.2, r.mape, f"{r.mape:.1f}%\nR² {r.r2:.2f}", ha="center", va="bottom",
                fontsize=8)
        if np.isfinite(r.nested_mape):
            ax.text(xx + 0.2, r.nested_mape, f"{r.nested_mape:.1f}%", ha="center", va="bottom",
                    fontsize=8)
    ax.axhline(10, color=SERIES["good"], ls="--", lw=1, label="10% target")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("event MAPE (%)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"Summary on the {len(common)} events both pipelines measured")
    fig.suptitle("Teacher vs student, area method (A) and volume method (V)", fontweight="bold",
                 fontsize=14)
    fig.tight_layout()
    return fig, table


def plot_offset_profile_methods(reports: dict):
    """For each method: best cross-validated MAPE at every offset, and the nested choices."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    for m, r in reports.items():
        g = r.table.groupby("offset_px").cv_mape.min()
        ax.plot(g.index, g.values, "o-", ms=4, lw=2, color=METHOD_COLORS.get(m),
                label=METHOD_LABEL.get(m, m))
        ax.axvline(r.model.offset_px, color=METHOD_COLORS.get(m), ls=":", lw=1.2)
    ax.set_xlabel("boundary offset δ (px; − shrink, + grow)")
    ax.set_ylabel("best cross-validated MAPE (%)")
    ax.legend(fontsize=8)
    ax.set_title("Effect of the offset (dotted = chosen)")
    ax = axes[1]
    w = 0.38
    for k, (m, r) in enumerate(reports.items()):
        if len(r.nested_choices):
            c = r.nested_choices.offset_px.value_counts().sort_index()
            ax.bar(c.index + (k - 0.5) * w, c.values, w, color=METHOD_COLORS.get(m), label=m)
    ax.set_xlabel("offset chosen (px)")
    ax.set_ylabel("held-out events")
    ax.legend(fontsize=8)
    ax.set_title("Offset chosen in each nested fold")
    fig.tight_layout()
    return fig


def plot_weight_storyboard(image: np.ndarray, result, bird, model, pixel_to_cm: float,
                           actual_kg: float | None = None, curve: pd.DataFrame | None = None,
                           title: str | None = None, age_days: float | None = None):
    """From the frame to the weight, showing exactly what the fitted method uses.

    * Area method (A): the offset mask, its pixel area and the fitted curve
      ``m = a A^b``.
    * Volume method (V): the offset mask cut into the **fitted** number of
      slices, the cylinders and ``m = a V^b``.

    ``curve`` (optional) holds the fitting events (``x`` = A or V, ``actual_kg``)
    to draw the fitted curve with this bird marked.
    """
    from broilerseg.massmodel import adjust_mask
    from broilerseg.volume import align_mask

    method = model.feature
    if method not in ("A", "V"):
        raise ValueError("the storyboard covers the one-term methods A and V")
    est = (model.estimate(bird.mask, pixel_to_cm, age_days) if age_days is not None
           else model.estimate(bird.mask, pixel_to_cm))
    feats = model.size_cm(bird.mask, pixel_to_cm)
    p = float(pixel_to_cm)
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3)
    image_ax(fig.add_subplot(gs[0, 0]), blend_masks(image, result), "1. SAM / YOLO masks")
    x1, y1, x2, y2 = crop_box(bird.mask, image.shape, pad=0.3)
    ax = fig.add_subplot(gs[0, 1])
    crop = image[y1:y2, x1:x2].copy()
    bm = bird.mask[y1:y2, x1:x2]
    adj = adjust_mask(bird.mask, model.offset_px)[y1:y2, x1:x2] > 0
    crop[adj] = (0.5 * crop[adj] + 0.5 * np.array(class_color("broiler")) * 255).astype(np.uint8)
    image_ax(ax, crop, f"2. Chosen bird, offset δ = {model.offset_px:+d} px")
    ax.contour(bm, levels=[0.5], colors="white", linewidths=1.2)
    ax.contour(adj, levels=[0.5], colors="red", linewidths=1.2)
    ax.text(0.02, 0.02, "white = YOLO/SAM outline\nred = after offset (used)", color="white",
            fontsize=8, transform=ax.transAxes, va="bottom",
            bbox={"fc": "black", "alpha": 0.5, "ec": "none"})
    aligned, ang = align_mask(adjust_mask(bird.mask, model.offset_px))
    area_px = int((aligned > 0).sum())
    if method == "A":
        ax = fig.add_subplot(gs[0, 2])
        image_ax(ax, aligned, f"3. Silhouette used: {area_px:,} px "
                 f"(rotated {ang:.1f}°)")
        ax = fig.add_subplot(gs[1, 0])
        shade = np.zeros((*aligned.shape, 3))
        shade[aligned > 0] = (0.1, 0.62, 0.47)
        image_ax(ax, (shade * 255).astype(np.uint8),
                 f"4. Area A = {area_px:,} px × ({p:.4f} cm/px)² = {feats['A']:.0f} cm²")
        ax = fig.add_subplot(gs[1, 1])
        _curve_panel(ax, model, "A", feats["A"], est.mass_kg, actual_kg, curve, "A (cm²)")
    else:
        ax = fig.add_subplot(gs[0, 2])
        image_ax(ax, est.aligned_mask, f"3. Aligned (rotated {est.angle_deg:.1f}°)")
        plot_slices(est, ax=fig.add_subplot(gs[1, 0]),
                    title=f"4. The fitted {est.n_slices} slices and their diameters")
        plot_cylinders_3d(est, ax=fig.add_subplot(gs[1, 1], projection="3d"),
                          title=f"5. {est.n_slices} cylinders: V = {feats['V']:,.0f} cm³")
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    eq = (f"{model.a:.4g} × A^{model.b:.3f}" if method == "A" else
          f"{model.a:.4g} × V^{model.b:.3f}")
    lines = [("method", "A (area)" if method == "A" else "V (volume)"),
             ("pixel_to_cm", f"{p:.5f} cm/px ({model.calib_method}, {model.calib_scope})"),
             ("offset δ", f"{model.offset_px:+d} px")]
    if method == "A":
        lines += [("area A", f"{area_px:,} px = {feats['A']:.0f} cm²")]
    else:
        sc = "one per pixel column" if model.slice_count is None else f"{model.slice_count}"
        lines += [("slices n (fitted)", sc), ("length", f"{feats['L']:.1f} cm"),
                  ("volume V", f"{feats['V']:,.0f} cm³")]
    lines += [("equation (kg)", f"m = {eq}"), ("ESTIMATE", fmt_weight(est.mass_kg))]
    if actual_kg is not None and np.isfinite(actual_kg):
        err = est.mass_kg - actual_kg
        lines += [("scale reading", fmt_weight(actual_kg)),
                  ("error", f"{fmt_weight(err, signed=True)} ({100 * err / actual_kg:+.1f}%)")]
    for k, (a, b) in enumerate(lines):
        bold = a in ("ESTIMATE", "error")
        ax6.text(0.0, 0.95 - k * 0.095, a, fontsize=11.5, transform=ax6.transAxes,
                 fontweight="bold" if bold else "normal")
        ax6.text(0.36, 0.95 - k * 0.095, b, fontsize=11.5, transform=ax6.transAxes,
                 fontweight="bold" if bold else "normal")
    ax6.set_title("6. Numbers (final fitted equation)", loc="left")
    if title:
        fig.suptitle(title, fontweight="bold", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def _curve_panel(ax, model, method, x_bird, m_bird, actual_kg, curve, xlabel):
    if curve is not None and len(curve):
        ax.scatter(curve.x, curve.actual_kg, s=16, color=SERIES["neutral"], alpha=0.6,
                   label="events (scale)")
        xs = np.linspace(curve.x.min() * 0.9, curve.x.max() * 1.1, 100)
    else:
        xs = np.linspace(x_bird * 0.5, x_bird * 1.5, 100)
    ax.plot(xs, model.a * xs ** model.b, color=METHOD_COLORS[method], lw=2,
            label=f"m = {model.a:.3g}·{method}^{model.b:.2f}")
    ax.scatter([x_bird], [m_bird], s=90, marker="D", color=METHOD_COLORS[method], zorder=4,
               edgecolor="black", label="this bird: estimate")
    if actual_kg is not None and np.isfinite(actual_kg):
        ax.scatter([x_bird], [actual_kg], s=90, marker="*", color="black", zorder=4,
                   label="this bird: scale")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("weight (kg)")
    ax.legend(fontsize=8)
    ax.set_title("5. Fitted equation")
