"""
Dipole morphology.

Each wave is expressed as a superposition of directional basis functions

    m(t) = sum_k  a_k * g_k(t) * u_k          (u_k a unit direction in 3-space)

so a "morphology" is a small list of (time, width, amplitude, direction).
Every lead is then a dot product. Nothing is authored per lead.

The pay-off is that pathologies compose. An inferior STEMI in the presence of
RBBB and LAFB is not a special case that had to be anticipated: the RBBB adds a
late rightward-anterior activation force, the LAFB rotates the dominant LV
force superiorly, the injury current adds an inferiorly-directed plateau, and
the twelve leads are whatever those three vectors project to.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .geometry import frontal, spherical, unit, territory_vector
from .waves import gauss, skew_gauss, ramp_plateau

__all__ = ["Bump", "Plateau", "BeatMorphology", "VENTRICULAR_SITES",
           "build_atrial", "build_qrs", "build_repolarisation", "ST_SHAPES"]


@dataclass
class Bump:
    """One Gaussian contribution to the dipole trajectory.

    A wave is a sum of these. ``direction`` is a unit 3-vector, ``amp`` the
    dipole magnitude, so the deflection any lead sees is ``amp * (direction
    dot lead_vector)`` -- which is why the same Bump can be upright in II and
    inverted in aVR without either being specified.
    """

    t: float                 # peak time, s, relative to wave onset
    sigma: float             # s
    amp: float               # dipole magnitude (mV at unit lead vector)
    direction: np.ndarray
    skew: float = 0.0


@dataclass
class Plateau:
    """A sustained dipole offset -- the ST segment.

    Rises over ``t_rise``, holds for ``t_hold``, decays over ``t_fall``.
    ``shape`` selects the contour (concave, convex, horizontal, upsloping,
    downsloping, tombstone, sagging).
    """

    t0: float
    t_rise: float
    t_hold: float
    t_fall: float
    amp: float
    direction: np.ndarray
    shape: str = "horizontal"


@dataclass
class BeatMorphology:
    """The complete dipole description of one beat, before projection.

    Carries the Bumps and Plateaus that make up P, QRS and T, plus the
    fiducial times (``qrs_onset``, ``t_offset``, ...) that become the
    per-beat ground truth, and ``label`` (N/V/A/P/F/E).
    """

    bumps: list[Bump] = field(default_factory=list)
    plateaus: list[Plateau] = field(default_factory=list)
    qrs_onset: float = 0.0
    qrs_duration: float = 0.09
    p_onset: Optional[float] = None
    p_duration: float = 0.10
    t_onset: Optional[float] = None
    t_offset: Optional[float] = None
    spike_mv: float = 0.0
    label: str = "N"


# --------------------------------------------------------------------------
# ventricular ectopic / pacing origins: the wavefront travels *away* from the
# site of origin, so the site determines the QRS axis and bundle-branch
# morphology automatically.
# --------------------------------------------------------------------------

VENTRICULAR_SITES: dict[str, np.ndarray] = {
    "rv_apex":        unit([0.50, -0.68, 0.42]),   # LBBB + superior axis
    "rv_outflow":     unit([0.38, 0.86, 0.34]),    # LBBB + inferior axis
    "rv_free_wall":   unit([0.82, 0.18, 0.30]),
    "rv_inflow":      unit([0.55, 0.35, 0.55]),
    "lv_apex":        unit([-0.42, -0.70, -0.50]),  # RBBB + superior axis
    "lv_lateral":     unit([-0.78, 0.16, -0.48]),
    "lv_posterior":   unit([-0.22, -0.72, -0.60]),  # LPF VT
    "lv_anterior":    unit([-0.28, 0.62, 0.66]),
    "lv_septal":      unit([-0.12, 0.58, -0.52]),   # fascicular, narrower
    "lv_basal":       unit([0.10, 0.90, -0.32]),
    "epicardial_lv":  unit([-0.60, -0.30, -0.62]),
}

_NARROW_ECTOPIC = {"lv_septal", "lv_posterior"}   # fascicular origins

ACCESSORY_PATHWAYS: dict[str, np.ndarray] = {
    # delta vector points away from the ventricular insertion of the pathway
    "left_lateral":       unit([-0.80, 0.20, -0.40]),
    "left_posteroseptal": unit([-0.25, -0.60, -0.70]),
    "posteroseptal":      unit([-0.15, -0.55, -0.78]),
    "right_lateral":      unit([0.82, 0.25, -0.35]),
    "right_anteroseptal": unit([0.55, 0.60, 0.45]),
}


ST_SHAPES = {
    "horizontal":  lambda x: np.ones_like(x),
    "concave":     lambda x: 1.0 - 0.32 * np.sin(np.pi * x),
    "convex":      lambda x: 1.0 + 0.26 * np.sin(np.pi * x),
    "tombstone":   lambda x: 1.0 + 0.45 * np.sin(np.pi * x) ** 0.55,
    "upsloping":   lambda x: 0.50 + 0.80 * x,
    "downsloping": lambda x: 1.28 - 0.90 * x,
    "sagging":     lambda x: 1.0 - 0.85 * np.sin(np.pi * x) ** 1.4,
}


# --------------------------------------------------------------------------
# atrial depolarisation
# --------------------------------------------------------------------------


def build_atrial(origin: str, hyper, p_axis_deg: float, p_dur: float,
                 k_mmol: float = 4.2, amp_scale: float = 1.0) -> BeatMorphology:
    """Right atrium activates first (rightward, anterior, inferior), the left
    atrium ~30 ms later (leftward, posterior, inferior). RAE amplifies the
    first, LAE amplifies and delays the second -- which is why RAE gives a
    tall peaked P in II and LAE a notched P in II with a deep terminal
    negativity in V1, without either being drawn."""
    m = BeatMorphology(p_onset=0.0, p_duration=p_dur, label="P")
    if origin == "retrograde":
        # activation runs caudo-cranially: P axis inverted
        d = frontal(p_axis_deg + 180.0, z=-0.15)
        m.bumps.append(Bump(t=0.045, sigma=0.018, amp=0.10 * amp_scale,
                            direction=d))
        m.p_duration = 0.075
        return m

    ra_amp = 0.112 * (1.0 + 1.9 * hyper.rae)
    la_amp = 0.098 * (1.0 + 1.4 * hyper.lae)
    la_delay = 0.030 + 0.030 * hyper.lae
    if k_mmol >= 6.5:                      # atrial standstill in hyperkalaemia
        f = max(0.0, 1.0 - (k_mmol - 6.5) / 1.3)
        ra_amp *= f
        la_amp *= f

    # RA activates first: inferior, slightly rightward, distinctly anterior.
    # LA follows ~30 ms later: inferior, leftward, posterior. That temporal and
    # spatial split is what makes P waves biphasic in V1.
    ra_dir = unit(frontal(p_axis_deg + 25.0, z=-0.55))
    la_dir = unit(frontal(p_axis_deg - 20.0, z=0.60))
    if origin == "atrial_ectopic":
        # ectopic focus: shift the P axis and shorten it
        ra_dir = unit(frontal(p_axis_deg - 40.0, z=-0.35))
        la_dir = unit(frontal(p_axis_deg - 55.0, z=0.45))

    sig = p_dur / 4.4
    m.bumps.append(Bump(t=p_dur * 0.32, sigma=sig, amp=ra_amp * amp_scale,
                        direction=ra_dir))
    m.bumps.append(Bump(t=p_dur * 0.32 + la_delay, sigma=sig * 1.15,
                        amp=la_amp * amp_scale, direction=la_dir))
    m.p_duration = p_dur + la_delay * 0.8
    return m


# --------------------------------------------------------------------------
# ventricular depolarisation
# --------------------------------------------------------------------------


def _normal_qrs(axis_deg: float, qrs_ms: float, amp: float) -> list[Bump]:
    """Three-front model of normal ventricular activation."""
    d = qrs_ms / 1000.0
    k = d / 0.090
    return [
        # 1. septum, left-to-right and anterior -> septal q in I/aVL/V5/V6,
        #    small r in V1
        Bump(t=0.013 * k, sigma=0.0072 * k, amp=0.20 * amp,
             direction=unit([-0.74, 0.26, -0.62])),
        # 2. right ventricular free wall (mostly cancelled by the LV)
        Bump(t=0.026 * k, sigma=0.0085 * k, amp=0.11 * amp,
             direction=unit([-0.38, 0.30, -0.88])),
        # 3. dominant left ventricular free wall + apex
        Bump(t=0.040 * k, sigma=0.0122 * k, amp=1.55 * amp,
             direction=unit(frontal(axis_deg, z=0.20))),
        # 4. late basal / posterobasal
        Bump(t=0.066 * k, sigma=0.0100 * k, amp=0.26 * amp,
             direction=unit(frontal(axis_deg - 150.0, z=0.55))),
    ]


def build_qrs(*, activation, patient, defect, hyper, preexc, intervals,
              axis_deg: float, qrs_ms: float, amp_scale: float,
              lesions: Sequence, k_mmol: float, high_rate: bool
              ) -> BeatMorphology:
    """Build the QRS dipole for one beat.

    Starts from the normal septal/free-wall/basal sequence for the patient's
    age and axis, then applies, in order: ectopic or paced origin site,
    bundle-branch and fascicular block, pre-excitation, hypertrophy,
    infarct Q waves, and potassium effect on QRS width. Each acts on the
    vector sequence, so combinations compose without enumeration.
    """
    m = BeatMorphology()
    origin = activation.origin
    site = activation.site

    # ---------------- ventricular ectopic / paced ---------------------
    if origin in ("ventricular", "paced_v", "fibrillation"):
        key = site or "rv_apex"
        if key.startswith("__poly__"):
            i = int(key.split("__poly__")[1])
            ang = 360.0 * i / 9.0
            base = unit([np.cos(np.radians(ang)) * 0.8,
                         np.sin(np.radians(ang)) * 0.9, 0.35 *
                         np.cos(np.radians(ang * 1.7))])
            # torsades: the axis rotates *and* the amplitude waxes and wanes
            amp_scale = amp_scale * (0.42 + 0.58 *
                                     abs(np.sin(np.pi * i / 9.0)))
        else:
            base = VENTRICULAR_SITES.get(key, VENTRICULAR_SITES["rv_apex"])
        wide = 0.130 if key in _NARROW_ECTOPIC else 0.160
        if origin == "paced_v":
            wide = 0.150
            m.spike_mv = 1.0
        k = wide / 0.090
        a = amp_scale * (1.25 if origin != "paced_v" else 1.15)
        m.bumps = [
            Bump(t=0.030 * k, sigma=0.016 * k, amp=0.55 * a,
                 direction=unit(base + 0.35 * unit(np.roll(base, 1)))),
            Bump(t=0.060 * k, sigma=0.021 * k, amp=1.75 * a, direction=base),
            Bump(t=0.098 * k, sigma=0.020 * k, amp=0.62 * a,
                 direction=unit(0.75 * base + 0.45 * unit([0, -base[1], base[2]]))),
        ]
        m.qrs_duration = wide
        m.label = "V" if origin == "ventricular" else "P"
        _apply_electrolytes_qrs(m, k_mmol)
        return m

    if origin == "junctional":
        qrs_ms = qrs_ms  # narrow, same as conducted
        m.label = "J"

    # ---------------- supraventricular ------------------------------
    bb = (defect.bundle_branch or "none")
    if defect.rate_related and not high_rate:
        bb = "none"
    fasc = (defect.fascicular or "none")

    # fascicular block rotates the dominant LV force before anything else
    if fasc == "lafb":
        axis_deg = min(axis_deg, -50.0)
    elif fasc == "lpfb":
        axis_deg = max(axis_deg, 105.0)

    # hypertrophy: bigger and slightly later dominant force
    if hyper.lvh > 0:
        amp_scale *= 1.0 + 0.85 * hyper.lvh
        qrs_ms += 18.0 * hyper.lvh
        axis_deg -= 18.0 * hyper.lvh
    if hyper.rvh > 0:
        qrs_ms += 8.0 * hyper.rvh
        axis_deg += 55.0 * hyper.rvh

    bumps = _normal_qrs(axis_deg, qrs_ms, amp_scale)

    if hyper.rvh > 0:
        bumps.append(Bump(t=0.030, sigma=0.012, amp=1.15 * hyper.rvh * amp_scale,
                          direction=unit([-0.55, 0.28, -0.79])))
    if hyper.hcm > 0:
        bumps[0].amp *= 1.0 + 3.2 * hyper.hcm      # giant septal forces

    dur = qrs_ms / 1000.0

    # ---------------- bundle branch block ----------------------------
    if bb in ("rbbb", "incomplete_rbbb"):
        w = 1.0 if bb == "rbbb" else 0.55
        dur = max(dur, 0.122 if bb == "rbbb" else 0.102)
        bumps.append(Bump(t=dur * 0.74, sigma=0.019, amp=0.72 * w * amp_scale,
                          direction=unit([-0.66, 0.10, -0.74])))
        bumps.append(Bump(t=dur * 0.96, sigma=0.021, amp=0.40 * w * amp_scale,
                          direction=unit([-0.72, -0.18, -0.62])))
        dur += 0.014 * w

    elif bb in ("lbbb", "incomplete_lbbb"):
        w = 1.0 if bb == "lbbb" else 0.5
        dur = max(dur, 0.142 if bb == "lbbb" else 0.112)
        bumps[0].amp *= (1.0 - 0.95 * w)          # septal q disappears
        bumps[1].amp *= (1.0 - 0.55 * w)
        bumps[2].t = dur * 0.44
        bumps[2].sigma *= 1.0 + 0.75 * w
        bumps[2].direction = unit(frontal(axis_deg - 12.0 * w, z=0.55))
        bumps[3].amp *= (1.0 - 0.4 * w)
        bumps.append(Bump(t=dur * 0.78, sigma=0.024, amp=0.85 * w * amp_scale,
                          direction=unit(frontal(axis_deg - 25.0, z=0.62))))
        dur += 0.010 * w

    elif bb == "ivcd":
        dur = max(dur, 0.118)
        for b in bumps:
            b.sigma *= 1.35

    if fasc == "lafb":
        bumps.append(Bump(t=0.020, sigma=0.008, amp=0.16 * amp_scale,
                          direction=frontal(105.0, z=0.1)))
        bumps.append(Bump(t=dur * 0.72, sigma=0.013, amp=0.30 * amp_scale,
                          direction=frontal(-70.0, z=0.25)))
        dur += 0.008
    elif fasc == "lpfb":
        bumps.append(Bump(t=0.020, sigma=0.008, amp=0.14 * amp_scale,
                          direction=frontal(-60.0, z=0.1)))
        dur += 0.008

    # ---------------- pre-excitation --------------------------------
    if preexc.present:
        d = ACCESSORY_PATHWAYS[preexc.pathway]
        f = preexc.delta_fraction
        delta = 0.050 * f
        bumps.append(Plateau_to_bump(d, delta, 0.42 * f * amp_scale))
        for b in bumps:
            b.t += delta * 0.55
        dur += delta

    # ---------------- infarct: loss of local activation force --------
    for les in lesions or []:
        if getattr(les, "q_waves", 0.0) > 0:
            tv = territory_vector(les.territory, les.culprit_artery)
            depth = float(les.q_waves)
            for b in bumps:
                proj = float(np.dot(unit(b.direction), tv))
                if proj > 0:
                    b.amp *= max(0.0, 1.0 - depth * proj)

    _apply_electrolytes_qrs_bumps(bumps, k_mmol)
    if k_mmol > 6.0:
        dur *= 1.0 + 0.45 * min((k_mmol - 6.0) / 2.5, 1.6)

    if defect.epsilon_wave:
        bumps.append(Bump(t=dur + 0.030, sigma=0.010, amp=0.06 * amp_scale,
                          direction=unit([-0.5, 0.2, -0.84])))

    if activation.aberrant and bb == "none":
        # Ashman phenomenon: functional RBBB on a short cycle
        bumps.append(Bump(t=dur * 0.80, sigma=0.018, amp=0.60 * amp_scale,
                          direction=unit([-0.66, 0.10, -0.74])))
        dur += 0.030

    m.bumps = bumps
    m.qrs_duration = dur
    if not m.label:
        m.label = "N"
    return m


def Plateau_to_bump(direction, width, amp) -> Bump:
    """Delta wave: a slow ramp, represented as a broad low bump at onset."""
    return Bump(t=width * 0.5, sigma=max(width * 0.42, 0.006), amp=amp,
                direction=direction)


def _apply_electrolytes_qrs(m: BeatMorphology, k: float) -> None:
    _apply_electrolytes_qrs_bumps(m.bumps, k)
    if k > 6.0:
        m.qrs_duration *= 1.0 + 0.4 * min((k - 6.0) / 2.5, 1.5)


def _apply_electrolytes_qrs_bumps(bumps: list[Bump], k: float) -> None:
    if k <= 6.0:
        return
    f = min((k - 6.0) / 2.5, 1.6)
    for b in bumps:
        b.sigma *= 1.0 + 0.55 * f
        b.t *= 1.0 + 0.45 * f


# --------------------------------------------------------------------------
# repolarisation
# --------------------------------------------------------------------------


def build_repolarisation(*, qrs: BeatMorphology, qrs_end: float, qt: float,
                         t_axis_deg: float, amp_scale: float,
                         lesions: Sequence, electro, hyper, defect,
                         beat_label: str, discordance: float) -> None:
    """Append ST and T components to `qrs` in place.

    `discordance` (0..1) is how strongly repolarisation should be driven by the
    *terminal depolarisation vector* rather than by the primary T axis. Any
    condition that grossly disturbs activation sequence -- BBB, ventricular
    ectopy, pacing, severe LVH, pre-excitation -- raises it, which is exactly
    the classical rule that the T wave opposes the terminal QRS. It is one
    number here rather than a table of per-lead expectations.
    """
    t_on = qrs_end + max(0.020, (qt - qrs.qrs_duration) * 0.28)
    t_peak = qrs.qrs_onset + qt * 0.74
    t_end = qrs.qrs_onset + qt
    t_sigma = max((t_end - t_on) * 0.30, 0.020)

    terminal = _terminal_vector(qrs)
    primary = unit(frontal(t_axis_deg, z=-0.50))
    t_dir = unit((1.0 - discordance) * primary - discordance * terminal)

    t_amp = 0.40 * amp_scale

    # ---- electrolytes ------------------------------------------------
    k = electro.potassium_mmol
    skew = 0.30                       # normal T: slow up, brisk down
    if k > 5.3:
        f = min((k - 5.3) / 2.2, 1.5)
        t_amp *= 1.0 + 1.25 * f
        t_sigma *= max(0.42, 1.0 - 0.45 * f)
        skew = 0.0                    # tall, narrow, symmetric, peaked
    elif k < 3.3:
        f = min((3.3 - k) / 1.3, 1.4)
        t_amp *= max(0.15, 1.0 - 0.75 * f)

    u_amp = 0.035 * amp_scale
    if k < 3.3:
        u_amp += 0.10 * amp_scale * min((3.3 - k) / 1.3, 1.4)

    # ---- hypertrophic strain ----------------------------------------
    if hyper.strain and (hyper.lvh > 0.55 or hyper.rvh > 0.55):
        sev = max(hyper.lvh, hyper.rvh)
        discordance = max(discordance, 0.55 + 0.35 * (sev - 0.55) / 0.45)
        t_dir = unit((1.0 - discordance) * primary - discordance * terminal)
        qrs.plateaus.append(Plateau(
            t0=qrs_end, t_rise=0.020, t_hold=max(t_on - qrs_end, 0.02),
            t_fall=0.030, amp=0.10 * sev * amp_scale,
            direction=-terminal, shape="downsloping"))
        t_amp *= 1.0 + 0.5 * sev

    if electro.digoxin_effect > 0:
        qrs.plateaus.append(Plateau(
            t0=qrs_end, t_rise=0.015, t_hold=max(t_on - qrs_end, 0.02),
            t_fall=0.025, amp=0.12 * electro.digoxin_effect * amp_scale,
            direction=-primary, shape="sagging"))
        t_amp *= max(0.3, 1.0 - 0.6 * electro.digoxin_effect)

    # ---- named ST/T lesions -----------------------------------------
    for les in lesions or []:
        _apply_lesion(qrs, les, qrs_end, t_on, t_peak, t_end, t_sigma,
                      amp_scale)
        if les.kind in ("hyperacute_t",):
            t_amp *= 1.0 + 0.6 * les.magnitude_mv / 0.2

    # ---- Brugada / J wave -------------------------------------------
    if defect.brugada_type:
        d = unit([-0.55, -0.25, -0.79])          # right precordial, superior
        shape = {1: "downsloping", 2: "convex", 3: "upsloping"}[defect.brugada_type]
        amp = {1: 0.28, 2: 0.20, 3: 0.12}[defect.brugada_type] * amp_scale
        qrs.plateaus.append(Plateau(
            t0=qrs_end - 0.010, t_rise=0.012,
            t_hold=max(t_on - qrs_end, 0.03), t_fall=0.040,
            amp=amp, direction=d, shape=shape))
    if defect.osborn_j_wave > 0:
        qrs.bumps.append(Bump(t=qrs_end + 0.014, sigma=0.014,
                              amp=defect.osborn_j_wave,
                              direction=unit(frontal(60.0, z=-0.3))))

    # ---- the T wave itself ------------------------------------------
    qrs.bumps.append(Bump(t=t_peak, sigma=t_sigma, amp=t_amp,
                          direction=t_dir, skew=skew))
    qrs.bumps.append(Bump(t=t_end + 0.075, sigma=0.038, amp=u_amp,
                          direction=primary, skew=0.2))
    qrs.t_onset = t_on
    qrs.t_offset = t_end


def _terminal_vector(qrs: BeatMorphology) -> np.ndarray:
    """Mean direction of the last third of depolarisation."""
    if not qrs.bumps:
        return unit([0.5, 0.7, 0.3])
    cut = qrs.qrs_duration * 0.55
    sel = [b for b in qrs.bumps if b.t >= cut] or [
        max(qrs.bumps, key=lambda b: b.amp)]
    v = np.zeros(3)
    for b in sel:
        v += b.amp * unit(b.direction)
    return unit(v) if np.linalg.norm(v) > 1e-9 else unit([0.5, 0.7, 0.3])


def _apply_lesion(qrs, les, qrs_end, t_on, t_peak, t_end, t_sigma, amp_scale):
    tv = territory_vector(les.territory, les.culprit_artery)
    mag = les.magnitude_mv * les.reciprocal_gain
    st_hold = max(t_on - qrs_end, 0.015)

    if les.kind in ("st_elevation", "pericarditis", "early_repolarisation",
                    "de_winter"):
        shape = les.shape
        if les.kind == "pericarditis":
            tv = territory_vector("pericardial")
            shape = "concave"
            # PR-segment depression: an atrial injury vector opposite the P
            qrs.plateaus.append(Plateau(
                t0=-0.090, t_rise=0.020, t_hold=0.060, t_fall=0.015,
                amp=0.055 * amp_scale, direction=-territory_vector("pericardial"),
                shape="horizontal"))
        if les.kind == "early_repolarisation":
            shape = "concave"
            qrs.bumps.append(Bump(t=qrs_end + 0.012, sigma=0.013,
                                  amp=0.09 * amp_scale, direction=tv))
        qrs.plateaus.append(Plateau(
            t0=qrs_end - 0.004, t_rise=0.014, t_hold=st_hold,
            t_fall=(t_end - t_on) * 0.85, amp=mag, direction=tv, shape=shape))
        if les.kind == "de_winter":
            qrs.plateaus.append(Plateau(
                t0=qrs_end - 0.004, t_rise=0.012, t_hold=st_hold,
                t_fall=0.020, amp=-mag * 1.6, direction=tv, shape="upsloping"))
            qrs.bumps.append(Bump(t=t_peak, sigma=t_sigma * 0.85,
                                  amp=0.78 * amp_scale, direction=tv, skew=0.0))
        elif les.evolution == "hyperacute":
            qrs.bumps.append(Bump(t=t_peak, sigma=t_sigma * 0.9,
                                  amp=0.55 * amp_scale, direction=tv, skew=0.05))
        elif les.evolution in ("subacute", "old"):
            qrs.bumps.append(Bump(t=t_peak, sigma=t_sigma,
                                  amp=-0.35 * amp_scale, direction=tv, skew=0.35))

    elif les.kind == "st_depression":
        qrs.plateaus.append(Plateau(
            t0=qrs_end - 0.004, t_rise=0.014, t_hold=st_hold,
            t_fall=(t_end - t_on) * 0.7, amp=-mag, direction=tv,
            shape=les.shape))

    elif les.kind == "strain":
        qrs.plateaus.append(Plateau(
            t0=qrs_end, t_rise=0.018, t_hold=st_hold, t_fall=0.030,
            amp=-mag, direction=tv, shape="downsloping"))
        qrs.bumps.append(Bump(t=t_peak, sigma=t_sigma,
                              amp=-(les.t_magnitude_mv or 0.30) * amp_scale,
                              direction=tv, skew=0.55))

    elif les.kind == "t_inversion":
        qrs.bumps.append(Bump(t=t_peak, sigma=t_sigma,
                              amp=-(les.t_magnitude_mv or mag * 2.0),
                              direction=tv, skew=0.05))

    elif les.kind == "hyperacute_t":
        qrs.bumps.append(Bump(t=t_peak * 0.97, sigma=t_sigma * 0.95,
                              amp=(les.t_magnitude_mv or 0.9) * amp_scale,
                              direction=tv, skew=0.0))
        qrs.plateaus.append(Plateau(
            t0=qrs_end, t_rise=0.014, t_hold=st_hold, t_fall=0.03,
            amp=mag * 0.4, direction=tv, shape="upsloping"))

    elif les.kind in ("wellens_a", "wellens_b"):
        if les.kind == "wellens_a":     # biphasic
            qrs.bumps.append(Bump(t=t_on + (t_peak - t_on) * 0.35,
                                  sigma=t_sigma * 0.55, amp=0.22 * amp_scale,
                                  direction=tv))
            qrs.bumps.append(Bump(t=t_peak + t_sigma * 0.5, sigma=t_sigma * 0.75,
                                  amp=-0.45 * amp_scale, direction=tv))
        else:                            # deep symmetric inversion
            qrs.bumps.append(Bump(t=t_peak, sigma=t_sigma * 0.95,
                                  amp=-0.75 * amp_scale, direction=tv, skew=0.0))

    elif les.kind == "flattening":
        qrs.bumps.append(Bump(t=t_peak, sigma=t_sigma,
                              amp=-0.18 * amp_scale, direction=tv, skew=0.2))
