r"""Richer mass equations: several shape features, an honest search, and dates.

The single-feature equation :math:`\hat m = a V^b` uses only the slice volume.
This module also fits equations on the silhouette **area** :math:`A`, body
**length** :math:`L` and **maximum width** :math:`W` (all in cm after the
boundary offset), alone or combined, as a linear model in log space:

.. math::

    \log \hat m \;=\; c_0 + \sum_j c_j \log x_j \qquad
    (x_j \in \{V, A, L, W\})

so every family is a power law, e.g. ``A`` gives :math:`\hat m = e^{c_0} A^{c_A}`
and ``L+W`` gives :math:`\hat m = e^{c_0} L^{c_L} W^{c_W}`. Optionally the flock
age (days since a start date, read from the video file names) is added as
:math:`c_a t + c_{a2} t^2`.

Fitting and scoring
-------------------
* Ridge-regularised weighted least squares in log space (log errors are
  relative errors, so this targets the MAPE). The ridge pulls each
  coefficient towards a physical value (:math:`V^1`, :math:`A^{1.5}`,
  :math:`L^1 W^2`) rather than towards 0.
* Every event has the same total weight. With ``robust=True``, frames whose
  size differs strongly from the other frames of the **same** bird (a
  partly hidden bird, a merged mask) get less weight. This uses the images
  only, never the scale, and no frame is removed.
* Every family x offset x trim x slice count x calibration is scored by
  leave-one-event-out cross-validation on the event error (median estimate
  per event). **Nested** cross-validation repeats the whole search without
  each event, which is the honest error of the complete procedure. Both are
  computed for all configurations at once with sufficient statistics, so the
  large search stays fast.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from broilerseg.massmodel import (
    _slice_label,
    _slice_value,
    _volume_px_from_aligned,
    adjust_mask,
    shape_size_px,
    trim_ends,
)
from broilerseg.volume import VolumeEstimate, align_mask, estimate_volume

AGE_SCALE_DAYS = 30.0  # age enters as t = days / 30 (keeps the ridge balanced)

# name: (terms, prior exponents, b fixed at 1)
FAMILIES: dict[str, tuple[tuple[str, ...], tuple[float, ...], bool]] = {
    "V, b=1": ((), (), True),
    "V": (("V",), (1.0,), False),
    "A": (("A",), (1.5,), False),
    "L+W": (("L", "W"), (1.0, 2.0), False),
    "V+A": (("V", "A"), (1.0, 0.0), False),
    "V+L+W": (("V", "L", "W"), (1.0, 0.0, 0.0), False),
    "A+L+W": (("A", "L", "W"), (1.5, 0.0, 0.0), False),
}
DEFAULT_FAMILIES = tuple(FAMILIES)


# ----------------------------------------------------------------------- dates
_DT = re.compile(r"(20\d{2})(\d{2})(\d{2})[_\-T ]?(\d{2})(\d{2})(\d{2})")
_D = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})")


def parse_video_datetime(name: str) -> pd.Timestamp:
    """Return the recording time in a file name like ``v00043_20250927_131719.mp4`` (or NaT)."""
    s = str(name)
    m = _DT.search(s)
    if m:
        try:
            return pd.Timestamp(*map(int, m.groups()))
        except ValueError:
            pass
    m = _D.search(s)
    if m:
        try:
            return pd.Timestamp(*map(int, m.groups()))
        except ValueError:
            pass
    return pd.NaT


def event_dates(records: pd.DataFrame) -> pd.Series:
    """Return the recording time of each event (date columns or video names)."""
    for c in ("datetime", "date", "recorded_at"):
        if c in records:
            t = pd.to_datetime(records[c], errors="coerce")
            if t.notna().any():
                return t.groupby(records.event_id.astype(str)).min()
    t = records.video_name.map(parse_video_datetime)
    return t.groupby(records.event_id.astype(str)).min()


def age_days(times, origin) -> np.ndarray:
    """Days (with fractions) from ``origin`` to each time."""
    t = pd.to_datetime(pd.Series(times))
    return ((t - pd.Timestamp(origin)).dt.total_seconds() / 86400.0).to_numpy(float)


# ----------------------------------------------------------------------- arrays
class _FeatArrays:
    """Log features of every bird for every shape / scale setting, as numpy arrays."""

    def __init__(self, features: pd.DataFrame, scales: pd.DataFrame,
                 ages: pd.Series | None = None):
        ids = np.array(sorted(features.sample_id.unique()))
        meta = features.drop_duplicates("sample_id").set_index("sample_id").loc[ids]
        self.ids = ids
        self.event = meta.event_id.astype(str).to_numpy()
        self.video = meta.video_name.to_numpy()
        self.actual = meta.actual_kg.to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.log_m = np.log(self.actual)
            key = features.set_index(["offset_px", "trim", "slice_count", "sample_id"])
            self.logv = {k: np.log(g.v_px.droplevel([0, 1, 2]).reindex(ids).to_numpy(float))
                         for k, g in key.groupby(level=[0, 1, 2], sort=False)}
            first = features.drop_duplicates(["offset_px", "sample_id"]).set_index(
                ["offset_px", "sample_id"])
            self.size = {}
            for off, g in first.groupby(level=0, sort=False):
                g = g.droplevel(0).reindex(ids)
                self.size[off] = {"L": np.log(g.length_px.to_numpy(float)),
                                  "W": np.log(g.width_px.to_numpy(float)),
                                  "A": np.log(g.area_px.to_numpy(float))}
            sk = scales.set_index(["calib_method", "calib_scope", "sample_id"]).pixel_to_cm
            self.logp = {k: np.log(g.droplevel([0, 1]).reindex(ids).to_numpy(float))
                         for k, g in sk.groupby(level=[0, 1], sort=False)}
        self.age = None
        if ages is not None:
            a = pd.Series(ages).reindex(ids).to_numpy(float) / AGE_SCALE_DAYS
            if np.isfinite(a).all():
                self.age = a
        self.events = np.array(sorted(set(self.event)))

    def columns(self, shape_key, scale_key) -> dict[str, np.ndarray]:
        """Log features in cm units for one setting."""
        off = shape_key[0]
        lp = self.logp[scale_key]
        s = self.size[off]
        out = {"V": self.logv[shape_key] + 3 * lp, "A": s["A"] + 2 * lp,
               "L": s["L"] + lp, "W": s["W"] + lp}
        if self.age is not None:
            out["age"] = self.age
            out["age2"] = self.age ** 2
        return out


def _family_terms(name: str) -> tuple[tuple[str, ...], tuple[float, ...], bool, bool]:
    with_age = name.endswith(" + age")
    base = name[:-6] if with_age else name
    terms, prior, fixed = FAMILIES[base]
    if with_age:
        terms, prior = terms + ("age", "age2"), prior + (0.0, 0.0)
    return terms, prior, fixed, with_age


def _robust_weights(size_index, g, n_events, c=1.5, floor=0.02):
    """Equal weight per event; frames far from their bird's median size get less."""
    med = np.zeros(n_events)
    mad = np.zeros(n_events)
    for e in range(n_events):
        v = size_index[g == e]
        med[e] = np.median(v)
        mad[e] = max(1.4826 * np.median(np.abs(v - med[e])), floor)
    z = np.abs(size_index - med[g]) / mad[g]
    h = np.minimum(1.0, c / np.maximum(z, 1e-12))
    tot = np.bincount(g, weights=h, minlength=n_events)
    return h / tot[g]


# ----------------------------------------------------------------------- core solver
def _solve_all(X, yt, o, w, g, n_events, beta0, ridge, act_ev, idx, nested):
    """Leave-one-event-out (and optionally all leave-two-out) fits from sufficient statistics.

    Returns the full fit, the out-of-fold event predictions (E,) and, when
    ``nested``, the inner event predictions Q[e, f] of event f by the model
    fitted without events e and f.
    """
    n, k = X.shape
    P = np.eye(k)
    P[0, 0] = 0.0
    Xw = X * w[:, None]
    G = np.zeros((n, n_events))
    G[np.arange(n), g] = 1.0
    S_e = (G.T @ (Xw[:, :, None] * X[:, None, :]).reshape(n, k * k)).reshape(n_events, k, k)
    t_e = G.T @ (Xw * yt[:, None])
    sw_e = G.T @ w
    S, t, sw = S_e.sum(0), t_e.sum(0), sw_e.sum()
    Pb = P @ beta0
    full = np.linalg.solve(S + ridge * sw * P, t + ridge * sw * Pb)
    lam = ridge * (sw - sw_e)
    A = S[None] - S_e + lam[:, None, None] * P[None]
    b = t[None] - t_e + lam[:, None] * Pb[None]
    beta = np.linalg.solve(A, b[..., None])[..., 0]                    # (E, k)
    oof = np.array([np.median(np.exp(X[i] @ beta[e] + o[i])) for e, i in enumerate(idx)])
    if not nested:
        return full, beta, oof, None
    lam2 = ridge * (sw - sw_e[:, None] - sw_e[None, :])
    A2 = S[None, None] - S_e[:, None] - S_e[None, :] + lam2[..., None, None] * P
    b2 = t[None, None] - t_e[:, None] - t_e[None, :] + lam2[..., None] * Pb
    diag = np.arange(n_events)
    A2[diag, diag] = np.eye(k)
    b2[diag, diag] = 0.0
    beta2 = np.linalg.solve(A2, b2[..., None])[..., 0]                  # (E, E, k)
    Q = np.empty((n_events, n_events))
    for f, i in enumerate(idx):
        lp = X[i] @ beta2[:, f, :].T + o[i][:, None]                     # (n_f, E)
        Q[:, f] = np.median(np.exp(lp), axis=0)
    Q[diag, diag] = np.nan
    return full, beta, oof, Q


def _crit(pred, act, select_by):
    err = pred - act
    if select_by == "mape":
        return np.abs(err) / act * 100
    return err ** 2


def _metrics(pred_ev, act_ev) -> dict:
    e = np.asarray(pred_ev, float) - np.asarray(act_ev, float)
    ok = np.isfinite(e)
    if not ok.any():
        return {"rmse_kg": np.nan, "mae_kg": np.nan, "bias_kg": np.nan, "mape": np.nan,
                "r2": np.nan, "within_10pct": np.nan}
    e, a = e[ok], np.asarray(act_ev, float)[ok]
    ss = np.sum((a - a.mean()) ** 2)
    return {"rmse_kg": float(np.sqrt(np.mean(e ** 2))), "mae_kg": float(np.mean(np.abs(e))),
            "bias_kg": float(np.mean(e)), "mape": float(np.mean(np.abs(e / a)) * 100),
            "r2": float(1 - np.sum(e ** 2) / ss) if ss > 0 else np.nan,
            "within_10pct": float(np.mean(np.abs(e / a) <= 0.10) * 100)}


# ----------------------------------------------------------------------- the model
@dataclass
class FeatureModel:
    r"""A fitted power-law equation on one or more shape features (see module docs).

    Has the same interface as :class:`broilerseg.massmodel.MassModel`
    (``predict``, ``estimate``, ``equation``, ``as_dict`` and the shape /
    calibration settings), so the rest of the pipeline can use either.
    """

    family: str
    terms: tuple
    coef: dict
    fixed_v: bool = False
    offset_px: int = 0
    trim: float = 0.0
    slice_count: int | None = None
    calib_method: str = "enclosing_circle"
    calib_scope: str = "video"
    age_origin: str | None = None
    robust: bool = True

    # --- features
    def size_cm(self, mask: np.ndarray, pixel_to_cm: float) -> dict:
        """Volume (cm^3), area (cm^2), length and maximum width (cm) after the offset."""
        aligned, _ = align_mask(adjust_mask(mask, self.offset_px))
        L, W, A = shape_size_px(aligned)
        v = _volume_px_from_aligned(aligned, self.trim, self.slice_count)
        p = float(pixel_to_cm)
        return {"V": v * p ** 3, "A": A * p ** 2, "L": L * p, "W": W * p}

    def _log_pred(self, feats: dict, age=None):
        c = self.coef
        out = c["intercept"] + (np.log(feats["V"]) if self.fixed_v else 0.0)
        for t in self.terms:
            if t in ("age", "age2"):
                if age is None:
                    raise ValueError("this equation needs the flock age (age_days)")
                a = np.asarray(age, float) / AGE_SCALE_DAYS
                out = out + c[t] * (a if t == "age" else a ** 2)
            else:
                out = out + c[t] * np.log(np.asarray(feats[t], float))
        return out

    def predict_from_features(self, V=None, A=None, L=None, W=None, age_days=None):
        """Mass (kg) from feature values in cm units (arrays allowed)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.exp(self._log_pred({"V": V, "A": A, "L": L, "W": W}, age_days))

    def predict(self, mask: np.ndarray, pixel_to_cm: float, age_days: float | None = None
                ) -> float:
        """Estimated mass in kg of one bird mask."""
        f = self.size_cm(mask, pixel_to_cm)
        if not all(f[t] > 0 for t in ("V", "A", "L", "W")):
            return float("nan")
        return float(np.exp(self._log_pred(f, age_days)))

    def age_for(self, when) -> float | None:
        """Flock age (days) at a time or a video file name, or None if not needed."""
        if self.age_origin is None:
            return None
        t = when if isinstance(when, pd.Timestamp) else parse_video_datetime(str(when))
        return float(age_days([t], self.age_origin)[0])

    def estimate(self, mask: np.ndarray, pixel_to_cm: float, age_days: float | None = None
                 ) -> VolumeEstimate:
        """Full :class:`VolumeEstimate` (for plots) with the fitted settings and mass."""
        aligned, angle = align_mask(adjust_mask(mask, self.offset_px))
        trimmed = trim_ends(aligned, self.trim).astype(np.uint8) * 255
        est = estimate_volume(trimmed, pixel_to_cm, 1000.0, self.slice_count, align=False)
        est.angle_deg = angle
        est.mass_kg = self.predict(mask, pixel_to_cm, age_days)
        est.density_kg_m3 = est.mass_kg / (est.volume_cm3 / 1e6) if est.volume_cm3 > 0 \
            else float("nan")
        return est

    # --- compatibility with MassModel
    @property
    def feature(self) -> str | None:
        """The single measurement of a one-term equation (``"A"``, ``"V"``, ...), else None."""
        if self.fixed_v:
            return "V"
        return self.terms[0] if len(self.terms) == 1 else None

    @property
    def a(self) -> float:
        """``a`` of ``m = a x^b`` for one-term equations (``A``, ``V``; NaN otherwise)."""
        if self.feature is None:
            return float("nan")
        return float(np.exp(self.coef["intercept"]))

    @property
    def b(self) -> float:
        """``b`` of ``m = a x^b`` for one-term equations (NaN otherwise)."""
        if self.fixed_v:
            return 1.0
        if self.feature is None:
            return float("nan")
        return float(self.coef[self.feature])

    def predict_from_volume(self, volume_cm3):
        """Mass from volume; only for the volume equations."""
        if self.feature != "V":
            raise ValueError(f"equation {self.family} is not a volume equation")
        return self.a * np.asarray(volume_cm3, float) ** self.b

    def effective_density(self, volume_cm3: float | None = None) -> float:
        """Density (kg/m^3) of a volume equation (at ``volume_cm3`` when b != 1)."""
        if self.feature != "V":
            return float("nan")
        if self.b == 1.0:
            return self.a * 1e6
        if volume_cm3 is not None:
            return self.a * volume_cm3 ** (self.b - 1) * 1e6
        return float("nan")

    def equation(self, unit: str = "kg") -> str:
        """Human-readable equation with the fitted numbers."""
        if unit != "kg":
            raise ValueError("broilerseg works in kilograms only")
        f = 1
        c = self.coef
        parts = [f"{np.exp(c['intercept']) * f:.5g}"]
        if self.fixed_v:
            parts.append("V")
        names = {"V": "V", "A": "A", "L": "L", "W": "W"}
        for t in self.terms:
            if t in names:
                parts.append(f"{names[t]}^{c[t]:.3f}")
        eq = " * ".join(parts)
        if "age" in self.terms:
            eq += (f" * exp({c['age']:+.3f} t {c['age2']:+.3f} t^2), t = days since "
                   f"{self.age_origin} / {AGE_SCALE_DAYS:.0f}")
        sc = "one per pixel column" if self.slice_count is None else f"{self.slice_count}"
        return (f"m [{unit}] = {eq}   [{self.family}; V cm^3, A cm^2, L and W cm]; "
                f"boundary offset {self.offset_px:+d} px, "
                + (f"end trim {100 * self.trim:.0f}% each end, " if self.trim else "")
                + f"slices: {sc}, p from {self.calib_method} ({self.calib_scope} median)")

    def as_dict(self) -> dict:
        """Parameters as a flat dictionary (JSON-ready)."""
        return {"family": self.family, "terms": list(self.terms), "coef": dict(self.coef),
                "fixed_v": self.fixed_v, "a": self.a, "b": self.b,
                "offset_px": self.offset_px, "trim": self.trim,
                "slice_count": _slice_label(self.slice_count),
                "calib_method": self.calib_method, "calib_scope": self.calib_scope,
                "age_origin": self.age_origin, "robust": self.robust,
                "effective_density_kg_m3": float(self.effective_density())}

    @classmethod
    def from_dict(cls, d: dict) -> FeatureModel:
        """Inverse of :meth:`as_dict`."""
        return cls(d["family"], tuple(d["terms"]), dict(d["coef"]), bool(d.get("fixed_v")),
                   int(d["offset_px"]), float(d["trim"]), _slice_value(d["slice_count"]),
                   d["calib_method"], d["calib_scope"], d.get("age_origin"),
                   bool(d.get("robust", True)))


def load_mass_model(d: dict):
    """Load a :class:`FeatureModel` or :class:`MassModel` from a saved ``mass_model.json`` dict."""
    if "family" in d and "coef" in d:
        return FeatureModel.from_dict(d)
    from broilerseg.massmodel import MassModel

    return MassModel(d["a"], d["b"], int(d["offset_px"]), float(d["trim"]),
                     _slice_value(d["slice_count"]), d["calib_method"], d["calib_scope"])


# ----------------------------------------------------------------------- the search
@dataclass
class FeatureFitReport:
    """Everything produced by :func:`fit_feature_models` (all errors out-of-fold)."""

    model: FeatureModel
    table: pd.DataFrame = field(repr=False)          # every family x setting, LOEO
    families: pd.DataFrame = field(repr=False)       # best per family: LOEO and nested
    oof_frames: pd.DataFrame = field(repr=False)
    oof_events: pd.DataFrame = field(repr=False)
    nested_choices: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)
    nested: dict = field(default_factory=dict)       # whole procedure, all families
    select_by: str = "mape"
    n_events: int = 0

    def summary(self) -> pd.Series:
        """Return the selected equation and its errors."""
        best = self.table.iloc[0]
        return pd.Series({"family": self.model.family, **{k: v for k, v in
                          self.model.as_dict().items() if k not in ("terms", "coef")},
                          "cv_mape": best.cv_mape, "cv_rmse_kg": best.cv_rmse_kg,
                          "cv_r2": best.cv_r2, "nested_mape": self.nested.get("mape"),
                          "nested_rmse_kg": self.nested.get("rmse_kg"),
                          "nested_r2": self.nested.get("r2"), "events": self.n_events})


def _simplicity(row) -> float:
    n_terms = len(_family_terms(row["family"])[0])
    return (n_terms + abs(row["offset_px"]) * 0.05 + row["trim"]
            + (row["slice_count"] != "per-column") * 0.01)


def fit_feature_models(features: pd.DataFrame, scales: pd.DataFrame,
                       families=DEFAULT_FAMILIES, select_by: str = "mape", ridge: float = 0.1,
                       robust: bool = True, ages: pd.Series | None = None,
                       age_origin: str | None = None, nested: bool = True,
                       progress: bool = True) -> FeatureFitReport:
    """Search every equation family and setting; score by (nested) leave-one-event-out CV.

    Parameters
    ----------
    features, scales : pandas.DataFrame
        From :func:`broilerseg.massmodel.build_feature_table` (version >= 0.8,
        with ``length_px``, ``width_px``, ``area_px``) and ``build_scale_table``.
    families : sequence of str
        Names from :data:`FAMILIES`; add ``" + age"`` to a name to include the
        flock age (needs ``ages``).
    select_by : {"mape", "rmse"}
        Error used to choose the equation and its settings.
    ridge : float
        Pull of the exponents towards their physical values (0 = none).
    robust : bool
        Down-weight frames whose size is far from the other frames of the same
        bird (label-free; nothing is removed).
    ages : pandas.Series, optional
        Flock age in days per ``sample_id`` (for the ``+ age`` families).
    age_origin : str, optional
        Start date the ages are counted from (stored with the model).
    nested : bool
        Nested cross-validation of the whole search (cheap here).
    progress : bool
        Show a progress bar.
    """
    if select_by not in ("mape", "rmse"):
        raise ValueError("select_by must be 'mape' or 'rmse'")
    if "area_px" not in features:
        raise ValueError("features lack length/width/area: rebuild them with broilerseg >= 0.8")
    arr = _FeatArrays(features, scales, ages)
    fams = [f for f in families if not (f.endswith(" + age") and arr.age is None)]
    if len(fams) < len(families):
        print("Families with age skipped: no age for every frame.")
    E = len(arr.events)
    if E < 3:
        raise ValueError("Need at least 3 weighing events")
    ev_index = {e: i for i, e in enumerate(arr.events)}
    g_all = np.array([ev_index[e] for e in arr.event])
    act_ev = np.array([np.median(arr.actual[g_all == i]) for i in range(E)])

    shape_keys = list(arr.logv)
    size_keys = sorted({(k[0], k[1], k[2]) for k in shape_keys if (k[1], k[2]) ==
                        (shape_keys[0][1], shape_keys[0][2])})
    jobs = []
    for fam in fams:
        terms, _, fixed, _ = _family_terms(fam)
        uses_v = fixed or "V" in terms
        keys = shape_keys if uses_v else size_keys
        jobs += [(fam, sk, pk) for sk, pk in itertools.product(keys, arr.logp)]
    it = jobs
    if progress:
        try:
            from tqdm.auto import tqdm

            it = tqdm(jobs, desc="Fitting equations")
        except ImportError:  # pragma: no cover
            pass

    rows, oof_all, inner_all = [], [], []
    for fam, sk, pk in it:
        terms, prior, fixed, _ = _family_terms(fam)
        cols = arr.columns(sk, pk)
        need = (["V"] if fixed else []) + [t for t in terms]
        ok = np.isfinite(arr.log_m).copy()
        for t in need:
            ok &= np.isfinite(cols[t])
        g = g_all[ok]
        if len(np.unique(g)) < E:
            continue
        X = np.column_stack([np.ones(ok.sum())] + [cols[t][ok] for t in terms])
        o = cols["V"][ok] if fixed else np.zeros(ok.sum())
        yt = arr.log_m[ok] - o
        size_index = cols["V"][ok] if "V" in cols and (fixed or "V" in terms) else (
            cols["A"][ok] if "A" in terms else cols["L"][ok] + cols["W"][ok])
        w = (_robust_weights(size_index, g, E) if robust
             else 1.0 / np.bincount(g, minlength=E)[g])
        idx = [np.flatnonzero(g == e) for e in range(E)]
        beta0 = np.r_[0.0, prior]
        full, _, oof, Q = _solve_all(X, yt, o, w, g, E, beta0, ridge, act_ev, idx, nested)
        met = _metrics(oof, act_ev)
        rows.append({"family": fam, "offset_px": sk[0], "trim": sk[1],
                     "slice_count": sk[2] if (fixed or "V" in terms) else "-",
                     "calib_method": pk[0], "calib_scope": pk[1],
                     **{f"cv_{k}": v for k, v in met.items()},
                     "coef": dict(zip(["intercept", *terms], map(float, full), strict=True))})
        oof_all.append(oof)
        if nested:
            c = _crit(Q, act_ev[None, :], select_by)
            inner_all.append(np.nanmean(c, axis=1))
    if not rows:
        raise ValueError("No setting covered every event (check calibrations / features)")
    table = pd.DataFrame(rows)
    key = "cv_mape" if select_by == "mape" else "cv_rmse_kg"
    table["_simple"] = table.apply(_simplicity, axis=1)
    table["_crit"] = table[key].round(4 if select_by == "mape" else 6)
    order = table.sort_values(["_crit", "_simple"]).index.to_numpy()
    oof_all = np.array(oof_all)

    # nested: for each held-out event pick the setting with the best inner error
    fam_rows = []
    nested_rows = []
    overall = {}
    if nested:
        inner_all = np.array(inner_all)
        simple = table._simple.to_numpy()

        def pick(mask_rows, e):
            c = np.where(mask_rows, inner_all[:, e], np.inf)
            best = np.nanmin(c)
            cand = np.flatnonzero(np.isclose(c, best, rtol=1e-4, atol=1e-9))
            return cand[np.argmin(simple[cand])]

        all_rows = np.ones(len(table), bool)
        pred = np.array([oof_all[pick(all_rows, e), e] for e in range(E)])
        overall = _metrics(pred, act_ev)
        for e in range(E):
            r = table.iloc[pick(all_rows, e)]
            nested_rows.append({"held_out_event": arr.events[e], "family": r.family,
                                "offset_px": r.offset_px, "trim": r.trim,
                                "slice_count": r.slice_count, "calib_method": r.calib_method,
                                "calib_scope": r.calib_scope, "actual_kg": act_ev[e],
                                "pred_kg": oof_all[pick(all_rows, e), e]})
    for fam in fams:
        m = (table.family == fam).to_numpy()
        if not m.any():
            continue
        best = table.loc[[i for i in order if m[i]][0]]
        row = {"family": fam, "terms": " + ".join(_family_terms(fam)[0]) or "V (b = 1)",
               **{c: best[c] for c in ("offset_px", "trim", "slice_count", "calib_method",
                                       "calib_scope", "cv_mape", "cv_rmse_kg", "cv_r2",
                                       "cv_within_10pct")}}
        if nested:
            p = np.array([oof_all[pick(m, e), e] for e in range(E)])
            nm = _metrics(p, act_ev)
            row.update({"nested_mape": nm["mape"], "nested_rmse_kg": nm["rmse_kg"],
                        "nested_r2": nm["r2"], "nested_within_10pct": nm["within_10pct"]})
        fam_rows.append(row)
    families_df = pd.DataFrame(fam_rows).sort_values(
        "nested_mape" if nested else "cv_mape").reset_index(drop=True)
    table = table.loc[order].drop(columns=["_simple", "_crit"]).reset_index(drop=True)

    best = table.iloc[0]
    terms, _, fixed, with_age = _family_terms(best.family)
    sc = best.slice_count if best.slice_count != "-" else "per-column"
    model = FeatureModel(best.family, terms, best.coef, fixed, int(best.offset_px),
                         float(best.trim), _slice_value(sc), best.calib_method,
                         best.calib_scope, age_origin if with_age else None, robust)
    shape_key = (best.offset_px, best.trim, sc)
    cols = arr.columns(shape_key, (best.calib_method, best.calib_scope))
    frames = pd.DataFrame({"sample_id": arr.ids, "event_id": arr.event, "video_name": arr.video,
                           "actual_kg": arr.actual,
                           "pixel_to_cm": np.exp(arr.logp[(best.calib_method,
                                                           best.calib_scope)]),
                           "volume_cm3": np.exp(cols["V"]), "area_cm2": np.exp(cols["A"]),
                           "length_cm": np.exp(cols["L"]), "width_cm": np.exp(cols["W"])})
    if arr.age is not None:
        frames["age_days"] = arr.age * AGE_SCALE_DAYS
    frames = frames[np.isfinite(frames[["volume_cm3", "area_cm2", "pixel_to_cm"]]).all(axis=1)
                    & (frames.volume_cm3 > 0)]
    # out-of-fold frame predictions of the selected equation
    X = np.column_stack([np.ones(len(frames))] + [np.log(frames[{"V": "volume_cm3",
                         "A": "area_cm2", "L": "length_cm", "W": "width_cm"}[t]])
                         if t in "VALW" else (frames.age_days / AGE_SCALE_DAYS) ** (
                             1 if t == "age" else 2) for t in terms])
    o = np.log(frames.volume_cm3.to_numpy()) if fixed else np.zeros(len(frames))
    g = np.array([ev_index[e] for e in frames.event_id])
    size_index = np.log(frames.volume_cm3.to_numpy()) if (fixed or "V" in terms) else (
        np.log(frames.area_cm2.to_numpy()) if "A" in terms else
        np.log(frames.length_cm.to_numpy() * frames.width_cm.to_numpy()))
    w = _robust_weights(size_index, g, E) if robust else 1.0 / np.bincount(g, minlength=E)[g]
    idx = [np.flatnonzero(g == e) for e in range(E)]
    _, beta, oof_ev, _ = _solve_all(X, np.log(frames.actual_kg.to_numpy()) - o, o, w, g, E,
                                    np.r_[0.0, _family_terms(best.family)[1]], ridge, act_ev,
                                    idx, False)
    frames["weight"] = w
    frames["pred_kg"] = np.exp(np.einsum("nk,nk->n", X, beta[g]) + o)
    frames["error_kg"] = frames.pred_kg - frames.actual_kg
    events = pd.DataFrame({"event_id": arr.events, "actual_kg": act_ev, "pred_kg": oof_ev,
                           "n_frames": [len(i) for i in idx]})
    events["error_kg"] = events.pred_kg - events.actual_kg
    events["pct_error"] = 100 * events.error_kg / events.actual_kg
    return FeatureFitReport(model, table, families_df, frames, events,
                            pd.DataFrame(nested_rows), overall, select_by, E)


def fitted_records_features(report: FeatureFitReport, records: pd.DataFrame) -> pd.DataFrame:
    """Return the records table recomputed with the selected equation (``pred_kg`` out-of-fold).

    Same columns as :func:`broilerseg.massmodel.fitted_records`, plus
    ``area_cm2``, ``length_cm``, ``width_cm`` and the frame ``weight`` used in
    the fit.
    """
    keep = ["sample_id", "volume_cm3", "pixel_to_cm", "pred_kg", "area_cm2", "length_cm",
            "width_cm", "weight"]
    oof = report.oof_frames[keep]
    drop = [c for c in ("volume_cm3", "pred_kg", "error_kg", "pct_error", "implied_density",
                        "pixel_to_cm", "area_cm2", "length_cm", "max_width_cm", "width_cm",
                        "weight") if c in records]
    r = records.drop(columns=drop).merge(oof, on="sample_id", how="left")
    m = report.model
    age = r.get("age_days") if m.age_origin else None
    if m.age_origin and age is None:
        age = r.video_name.map(m.age_for)
    r["pred_final_kg"] = m.predict_from_features(r.volume_cm3, r.area_cm2, r.length_cm,
                                                 r.width_cm, age)
    r["max_width_cm"] = r.width_cm
    r["error_kg"] = r.pred_kg - r.actual_kg
    r["pct_error"] = 100 * r.error_kg / r.actual_kg
    r["implied_density"] = r.actual_kg / (r.volume_cm3 / 1e6)
    if "status" in r:
        r["status"] = np.where(r.pred_kg.isna() & (r.status == "ok"), "no_fitted_volume",
                               r.status)
    return r


# ----------------------------------------------------------------------- correlation
def feature_correlation_table(features: pd.DataFrame, scales: pd.DataFrame, offset_px: int = 0,
                              trim: float = 0.0, calib_method: str = "enclosing_circle",
                              calib_scope: str = "video", level: str = "event",
                              estimates: pd.DataFrame | None = None,
                              slices=(4, 10, None)) -> pd.DataFrame:
    """Wide table for a correlation matrix: weight, V for every slice count, L, W, A.

    One row per event (medians over its frames) or per frame. Volumes use the
    given offset, trim and calibration and only the slice counts in ``slices``
    (``None`` = one slice per pixel column; ``slices=None`` keeps every count
    in ``features``); ``estimates`` (``sample_id``, ``pred_kg``) adds the
    model's estimate as a column.
    """
    f = features[(features.offset_px == offset_px) & (np.isclose(features.trim, trim))]
    if f.empty:
        raise ValueError("no features for that offset / trim")
    p = scales[(scales.calib_method == calib_method) & (scales.calib_scope == calib_scope)
               ].set_index("sample_id").pixel_to_cm
    f = f.assign(p=f.sample_id.map(p))

    def order(v):
        return np.inf if v == "per-column" else float(v)

    wide = f.pivot_table(index="sample_id", columns="slice_count", values="v_px",
                         aggfunc="first")
    if slices is not None:
        want = [_slice_label(k) for k in slices]
        missing = [w for w in want if w not in wide.columns]
        if missing:
            raise ValueError(f"slice counts {missing} are not in the feature table "
                             f"(available: {list(wide.columns)})")
        wide = wide[want]
    wide = wide[sorted(wide.columns, key=order)]
    base = f.drop_duplicates("sample_id").set_index("sample_id")
    pp = base.p.reindex(wide.index)
    out = pd.DataFrame(index=wide.index)
    out["event_id"] = base.event_id.astype(str)
    out["weight (scale)"] = base.actual_kg
    if estimates is not None:
        out["weight (estimate)"] = estimates.set_index("sample_id").pred_kg.reindex(out.index)
    for c in wide.columns:
        out[f"V, {c} slices" if c != "per-column" else "V, per column"] = wide[c] * pp ** 3
    out["length"] = base.length_px * pp
    out["max width"] = base.width_px * pp
    out["area"] = base.area_px * pp ** 2
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    if level == "event":
        out = out.groupby("event_id").median(numeric_only=True)
    else:
        out = out.drop(columns="event_id")
    return out


def slice_effect(report: FeatureFitReport, corr_table: pd.DataFrame) -> pd.DataFrame:
    """Per slice count: correlation of V with the weight and the best LOEO error of ``V``."""
    t = report.table
    v = t[t.family.isin(["V", "V, b=1"])]
    best = v.groupby("slice_count").agg(cv_mape=("cv_mape", "min"),
                                        cv_rmse_kg=("cv_rmse_kg", "min")).reset_index()
    rows = []
    for c in corr_table.columns:
        if c.startswith("V, "):
            n = "per-column" if c == "V, per column" else int(c.split()[1])
            rows.append({"slice_count": n,
                         "pearson_r": corr_table[c].corr(corr_table["weight (scale)"]),
                         "spearman_rho": corr_table[c].corr(corr_table["weight (scale)"],
                                                            method="spearman")})
    out = pd.DataFrame(rows).merge(best, on="slice_count", how="left")
    out["_o"] = out.slice_count.map(lambda v: np.inf if v == "per-column" else v)
    return out.sort_values("_o").drop(columns="_o").reset_index(drop=True)


# ----------------------------------------------------------------------- methods A and V
METHODS = ("A", "V")
METHOD_NAMES = {"A": "Area method: m = a A^b", "V": "Volume method: m = a V^b"}


def fit_methods(features: pd.DataFrame, scales: pd.DataFrame, methods=METHODS,
                **kwargs) -> dict[str, FeatureFitReport]:
    """Fit each method separately (its own offset, slices, calibration, ``a`` and ``b``).

    ``methods`` are family names, normally ``("A", "V")``; ``kwargs`` go to
    :func:`fit_feature_models` (``select_by``, ``ridge``, ``robust``, ``nested`` ...).
    Each report's ``nested`` dict is the honest error of that method's own search.
    """
    out = {}
    for m in methods:
        if m not in FAMILIES:
            raise ValueError(f"unknown method {m!r}; choose from {list(FAMILIES)}")
        out[m] = fit_feature_models(features, scales, families=[m], **kwargs)
    return out


def methods_summary(reports: dict[str, FeatureFitReport]) -> pd.DataFrame:
    """One row per method: fitted equation, settings and cross-validated / nested errors."""
    rows = []
    for m, r in reports.items():
        mod = r.model
        best = r.table.iloc[0]
        rows.append({"method": m, "equation": METHOD_NAMES.get(m, m), "a": mod.a, "b": mod.b,
                     "offset_px": mod.offset_px,
                     "slices": (("per column" if mod.slice_count is None else mod.slice_count)
                                if mod.feature == "V" else "-"),
                     "calibration": f"{mod.calib_method} / {mod.calib_scope}",
                     "events": r.n_events, "cv_mape": best.cv_mape, "cv_rmse_kg": best.cv_rmse_kg,
                     "cv_r2": best.cv_r2, "nested_mape": r.nested.get("mape", np.nan),
                     "nested_rmse_kg": r.nested.get("rmse_kg", np.nan),
                     "nested_r2": r.nested.get("r2", np.nan),
                     "nested_within_10pct": r.nested.get("within_10pct", np.nan)})
    return pd.DataFrame(rows)


def save_methods(reports: dict[str, FeatureFitReport], records: pd.DataFrame, out_dir,
                 extra: dict | None = None) -> dict[str, pd.DataFrame]:
    """Write ``records_fitted_<m>.csv``, ``equation_<m>.json`` and ``methods_summary.csv``.

    Returns the fitted records of every method (``pred_kg`` out-of-fold).
    """
    import json
    from pathlib import Path

    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    summ = methods_summary(reports).set_index("method")
    fitted = {}
    for m, r in reports.items():
        fitted[m] = fitted_records_features(r, records)
        fitted[m].to_csv(out / f"records_fitted_{m}.csv", index=False)
        info = {**r.model.as_dict(), "method": m,
                **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                   for k, v in summ.loc[m].items() if k not in ("a", "b")},
                **(extra or {})}
        (out / f"equation_{m}.json").write_text(json.dumps(info, indent=2, default=str))
    summ.reset_index().to_csv(out / "methods_summary.csv", index=False)
    return fitted


def load_methods(out_dir) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Read what :func:`save_methods` wrote (empty if the folder has no method files)."""
    from pathlib import Path

    d = Path(out_dir).expanduser()
    if not (d / "methods_summary.csv").is_file():
        return pd.DataFrame(), {}
    summ = pd.read_csv(d / "methods_summary.csv")
    recs = {}
    for m in summ.method:
        f = d / f"records_fitted_{m}.csv"
        if f.is_file():
            r = pd.read_csv(f)
            r["event_id"] = r.event_id.astype(str)
            recs[m] = r
    return summ, recs
