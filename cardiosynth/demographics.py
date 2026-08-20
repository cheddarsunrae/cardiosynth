"""Age- and sex-dependent normal values.

Paediatric ECGs are not scaled-down adult ECGs: the newborn right ventricle is
the dominant chamber, so the axis is rightward, V1 shows a dominant R, and T
waves in V1-V3 invert during the first week and stay inverted for years. All of
that follows here from age-dependent axis, RV force and juvenile T-wave terms.
"""
from __future__ import annotations

import numpy as np

__all__ = ["normal_values", "qt_from_qtc", "qtc_from_qt"]

# age (years) -> (rate, PR ms, QRS ms, QTc ms, frontal axis deg, RV force,
#                 amplitude scale, P duration ms)
_TABLE = np.array([
    #  age    rate    PR    QRS   QTc   axis   rvf   amp    pdur
    [0.00,  145.0,  100.0, 62.0, 410.0, 135.0, 1.00, 0.72,  55.0],
    [0.08,  145.0,  100.0, 65.0, 410.0, 110.0, 0.85, 0.78,  58.0],
    [0.25,  135.0,  105.0, 66.0, 410.0,  75.0, 0.62, 0.85,  62.0],
    [0.50,  130.0,  108.0, 68.0, 410.0,  62.0, 0.48, 0.90,  65.0],
    [1.00,  120.0,  112.0, 70.0, 412.0,  58.0, 0.36, 0.96,  70.0],
    [3.00,  105.0,  120.0, 72.0, 412.0,  55.0, 0.24, 1.02,  76.0],
    [5.00,   98.0,  126.0, 75.0, 412.0,  55.0, 0.18, 1.05,  80.0],
    [8.00,   88.0,  134.0, 78.0, 410.0,  55.0, 0.12, 1.06,  84.0],
    [12.00,  80.0,  142.0, 82.0, 408.0,  55.0, 0.07, 1.04,  88.0],
    [16.00,  74.0,  150.0, 86.0, 405.0,  50.0, 0.03, 1.02,  92.0],
    [25.00,  72.0,  158.0, 90.0, 402.0,  45.0, 0.00, 1.00,  96.0],
    [45.00,  70.0,  162.0, 92.0, 405.0,  38.0, 0.00, 0.98, 100.0],
    [65.00,  68.0,  170.0, 95.0, 412.0,  28.0, 0.00, 0.92, 106.0],
    [85.00,  70.0,  180.0, 98.0, 420.0,  18.0, 0.00, 0.84, 112.0],
])

_BODY = {"normal": 1.00, "thin": 1.18, "obese": 0.72,
         "pregnant": 0.88, "barrel_chest": 0.70}


def normal_values(age_years: float, sex: str = "unspecified",
                  habitus: str = "normal") -> dict:
    """Normative intervals and amplitudes for an age and sex.

    Returns a dict with ``rate``, ``pr_ms``, ``qrs_ms``, ``qtc_ms``,
    ``axis_deg`` (frontal QRS axis), ``p_axis_deg``, ``t_axis_deg``,
    ``p_duration_ms``, ``j_point_mv``, ``amp_scale``, ``juvenile_t``
    (persistent juvenile T-wave inversion), and ``rv_force`` -- the
    right-ventricular contribution, which is high in neonates and is why
    infant ECGs are right-axis with a dominant V1 R wave rather than that
    being a special case.

    Interpolated from a table spanning 0-95 years; habitus scales amplitude
    (obesity attenuates, thin habitus exaggerates).
    """
    a = float(np.clip(age_years, 0.0, 95.0))
    cols = [np.interp(a, _TABLE[:, 0], _TABLE[:, i])
            for i in range(1, _TABLE.shape[1])]
    rate, pr, qrs, qtc, axis, rvf, amp, pdur = cols

    if sex == "female":
        qtc += 12.0
        qrs -= 4.0
        amp *= 0.86            # smaller thoracic voltage
        rate += 3.0
        j_point = 0.02
    elif sex == "male":
        qrs += 2.0
        amp *= 1.06
        j_point = 0.08 if a < 40 else 0.05
    else:
        j_point = 0.05
    if a < 16:
        j_point += 0.03

    amp *= _BODY.get(habitus, 1.0)

    # juvenile T-wave pattern strength in V1-V3 (1.0 = newborn/child)
    juvenile_t = float(np.interp(a, [0.02, 0.05, 1.0, 8.0, 12.0, 16.0, 25.0, 40.0],
                                 [0.0, 1.0, 1.0, 0.85, 0.55, 0.25, 0.06, 0.0]))
    return dict(rate=rate, pr_ms=pr, qrs_ms=qrs, qtc_ms=qtc,
                axis_deg=axis, rv_force=rvf, amp_scale=amp,
                p_duration_ms=pdur, j_point_mv=j_point,
                juvenile_t=juvenile_t,
                t_axis_deg=axis * 0.72 + 8.0,
                p_axis_deg=float(np.clip(axis * 0.35 + 40.0, 20.0, 75.0)))


def qt_from_qtc(qtc_ms: float, rr_s: float, formula: str = "bazett") -> float:
    """Un-correct a QTc back to a measured QT at cycle length ``rr_s``.

    ``formula``: bazett, fridericia, framingham or hodges.
    """
    rr = max(rr_s, 0.2)
    if formula == "bazett":
        return qtc_ms * np.sqrt(rr)
    if formula == "fridericia":
        return qtc_ms * rr ** (1 / 3)
    if formula == "framingham":
        return qtc_ms - 154.0 * (1.0 - rr)
    if formula == "hodges":
        return qtc_ms - 1.75 * (60.0 / rr - 60.0)
    raise ValueError(f"unknown QTc formula {formula!r}")


def qtc_from_qt(qt_ms: float, rr_s: float, formula: str = "bazett") -> float:
    """Rate-correct a measured QT. ``formula``: bazett, fridericia,
    framingham or hodges."""
    rr = max(rr_s, 0.2)
    if formula == "bazett":
        return qt_ms / np.sqrt(rr)
    if formula == "fridericia":
        return qt_ms / rr ** (1 / 3)
    if formula == "framingham":
        return qt_ms + 154.0 * (1.0 - rr)
    if formula == "hodges":
        return qt_ms + 1.75 * (60.0 / rr - 60.0)
    raise ValueError(f"unknown QTc formula {formula!r}")
