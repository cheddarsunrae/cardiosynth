"""
Coordinate system, lead field vectors, and anatomical direction vectors.

COORDINATE CONVENTION (right-handed, heart-centred, Frank-like)
    +x : patient LEFT
    +y : INFERIOR (caudal)
    +z : POSTERIOR

A lead voltage is the dot product of the instantaneous heart dipole moment
m(t) (mV-equivalent) with that lead's *lead vector* L:

    V_lead(t) = m(t) . L_lead

This single rule is what makes the whole library physiologically consistent:
reciprocal ST change, axis deviation, R-wave progression, and pathologic Q
waves are all emergent consequences of vector geometry, never hand-authored
per-lead special cases.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "unit", "frontal", "spherical", "frontal_axis_deg",
    "LEAD_NAMES", "LIMB_LEADS", "PRECORDIAL_LEADS", "EXTRA_LEADS",
    "lead_vectors", "TERRITORY", "territory_vector",
]

# --------------------------------------------------------------------------
# vector helpers
# --------------------------------------------------------------------------


def unit(v) -> np.ndarray:
    """Normalise to a unit 3-vector (zero vectors are returned unchanged)."""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def frontal(angle_deg: float, z: float = 0.0) -> np.ndarray:
    """Unit vector at `angle_deg` on the hexaxial reference system.

    0 deg = lead I (patient left), +90 deg = aVF (inferior),
    -30 deg = aVL, -150 deg = aVR.
    """
    a = np.radians(angle_deg)
    return unit([np.cos(a), np.sin(a), z])


def spherical(frontal_deg: float, transverse_deg: float) -> np.ndarray:
    """Direction from a frontal-plane angle and a transverse (horizontal)
    plane angle. transverse_deg: 0 = left (V6), +90 = anterior, 180 = right,
    -90 = posterior."""
    fa = np.radians(frontal_deg)
    ta = np.radians(transverse_deg)
    horiz = np.cos(fa)                     # magnitude in the transverse plane
    return unit([horiz * np.cos(ta), np.sin(fa), -horiz * np.sin(ta)])


def frontal_axis_deg(v) -> float:
    """Frontal-plane axis of a vector, in hexaxial degrees."""
    v = np.asarray(v, dtype=float)
    return float(np.degrees(np.arctan2(v[1], v[0])))


# --------------------------------------------------------------------------
# lead field
# --------------------------------------------------------------------------

LIMB_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF"]
PRECORDIAL_LEADS = ["V1", "V2", "V3", "V4", "V5", "V6"]
EXTRA_LEADS = ["V3R", "V4R", "V7", "V8", "V9"]
LEAD_NAMES = LIMB_LEADS + PRECORDIAL_LEADS

# Frontal plane. Only I and II are primitive; the other four are derived by
# Einthoven/Goldberger arithmetic so that II == I + III holds *exactly*, as it
# must on any real ECG.
_FRONTAL_GAIN = 0.62      # limb electrodes are far from the heart -> smaller

# Precordial geometry: (transverse angle deg, superior/inferior tilt,
# proximity weight).  Transverse angle 0 = directly left (V6), +90 = straight
# anterior.  Weight encodes 1/r^2-ish proximity of each chest electrode.
_PRECORDIAL_GEOM = {
    "V1": (118.0, -0.16, 0.82),
    "V2": (100.0, -0.10, 1.18),
    "V3": (76.0, -0.02, 1.42),
    "V4": (52.0, 0.10, 1.75),
    "V5": (27.0, 0.12, 1.30),
    "V6": (3.0, 0.12, 0.86),
    # right sided and posterior leads
    "V3R": (140.0, -0.10, 0.78),
    "V4R": (156.0, -0.04, 0.70),
    "V7": (-24.0, 0.06, 0.78),
    "V8": (-52.0, 0.04, 0.70),
    "V9": (-80.0, 0.02, 0.66),
}


def _precordial_vector(name: str, rotation_deg: float = 0.0,
                       vertical_shift: float = 0.0) -> np.ndarray:
    ta, tilt, w = _PRECORDIAL_GEOM[name]
    ta = ta + rotation_deg
    a = np.radians(ta)
    v = np.array([np.cos(a), tilt + vertical_shift, -np.sin(a)])
    return unit(v) * w


def lead_vectors(rotation_deg: float = 0.0,
                 vertical_shift: float = 0.0,
                 frontal_gain: float = _FRONTAL_GAIN,
                 precordial_gain: float = 1.0,
                 include_extra: bool = False) -> dict[str, np.ndarray]:
    """Build the lead vector set.

    Parameters
    ----------
    rotation_deg
        Cardiac rotation about the long axis. Positive = counter-clockwise as
        viewed from below (clockwise rotation of transition zone toward V6 is
        negative). Shifts R-wave progression exactly the way body habitus,
        COPD, or RV dilatation do.
    vertical_shift
        Positive moves the effective electrode row caudal relative to the
        heart (horizontal / high-diaphragm heart).
    """
    L: dict[str, np.ndarray] = {}
    LI = frontal(0.0) * frontal_gain
    LII = frontal(60.0) * frontal_gain
    L["I"] = LI
    L["II"] = LII
    L["III"] = LII - LI
    L["aVR"] = -(LI + LII) / 2.0
    L["aVL"] = LI - LII / 2.0
    L["aVF"] = LII - LI / 2.0
    names = list(PRECORDIAL_LEADS)
    if include_extra:
        names += EXTRA_LEADS
    for n in names:
        L[n] = _precordial_vector(n, rotation_deg, vertical_shift) * precordial_gain
    return L


# --------------------------------------------------------------------------
# anatomical territories
# --------------------------------------------------------------------------
# Direction *toward* the region of myocardium, from the electrical centre of
# the heart. An epicardial injury current points toward the injured wall, so
# ST elevation appears in leads facing it and reciprocal depression in leads
# facing away -- entirely emergent from the dot product.

TERRITORY = {
    "septal":        spherical(frontal_deg=5.0,   transverse_deg=95.0),
    "anterior":      spherical(frontal_deg=8.0,   transverse_deg=72.0),
    "anteroseptal":  spherical(frontal_deg=6.0,   transverse_deg=84.0),
    "apical":        spherical(frontal_deg=48.0,  transverse_deg=55.0),
    "anterolateral": spherical(frontal_deg=-5.0,  transverse_deg=35.0),
    "lateral":       spherical(frontal_deg=-12.0, transverse_deg=6.0),
    "high_lateral":  spherical(frontal_deg=-38.0, transverse_deg=-6.0),
    "inferior":      spherical(frontal_deg=84.0,  transverse_deg=-20.0),
    "inferolateral": spherical(frontal_deg=62.0,  transverse_deg=-16.0),
    "inferoseptal":  spherical(frontal_deg=76.0,  transverse_deg=30.0),
    "posterior":     spherical(frontal_deg=15.0,  transverse_deg=-70.0),
    "inferobasal":   spherical(frontal_deg=42.0,  transverse_deg=-60.0),
    "right_ventricle": spherical(frontal_deg=10.0, transverse_deg=145.0),
    "rv_outflow":    spherical(frontal_deg=-30.0, transverse_deg=120.0),
    # The whole LV endocardial shell. Diffuse subendocardial ischaemia is a
    # *negative* deviation along this vector, which therefore points the
    # resulting ST vector at aVR -- global ST depression with aVR elevation,
    # emergent rather than tabulated.
    "subendocardial": spherical(frontal_deg=30.0, transverse_deg=25.0),
    "global":         spherical(frontal_deg=30.0, transverse_deg=25.0),
    # Pericardial inflammation is diffuse and epicardial: apex-directed.
    "pericardial":   spherical(frontal_deg=45.0, transverse_deg=45.0),
}

# Which artery, when it is the culprit, tilts an inferior injury vector which
# way. RCA occlusion sends the vector rightward (III > II, ST elev in V4R);
# LCx sends it leftward (II >= III, lateral involvement).
ARTERY_TILT = {
    "rca":   frontal(112.0, z=0.05),      # III > II, RV involvement
    "lcx":   spherical(66.0, -45.0),      # II >= III, posterolateral
    "lad":   frontal(-32.0, z=-0.80),     # anterior + aVL, inferior reciprocal
    "d1":    frontal(-42.0, z=-0.25),     # high lateral
    "om":    spherical(-6.0, -25.0),      # posterolateral
    "lmca":  frontal(-150.0, z=0.25),     # global subendocardial, aVR pattern
    "wraparound_lad": frontal(58.0, z=-0.62),
}


def territory_vector(name: str, culprit: str | None = None,
                     blend: float = 0.50) -> np.ndarray:
    """Direction vector for a named territory, optionally biased toward the
    signature of a culprit artery."""
    if name not in TERRITORY:
        raise KeyError(
            f"unknown territory {name!r}; known: {sorted(TERRITORY)}")
    v = TERRITORY[name]
    if culprit:
        key = culprit.lower()
        if key not in ARTERY_TILT:
            raise KeyError(
                f"unknown artery {culprit!r}; known: {sorted(ARTERY_TILT)}")
        v = unit((1.0 - blend) * v + blend * ARTERY_TILT[key])
    return v
