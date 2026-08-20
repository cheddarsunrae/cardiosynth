"""User-facing configuration objects."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence

__all__ = ["Patient", "Intervals", "ConductionDefect", "STTLesion",
           "Electrolytes", "Hypertrophy", "Preexcitation", "Pacemaker",
           "ArtifactSpec", "AcquisitionSpec"]

Territory = str
STShape = Literal["concave", "convex", "horizontal", "upsloping",
                  "downsloping", "tombstone", "sagging"]


@dataclass
class Patient:
    """Who is attached to the machine, and how.

    Age and sex drive the normative intervals, axis and amplitudes
    (:func:`cardiosynth.normal_values`), so a 3-year-old is right-axis with a
    dominant V1 R wave without any extra flags. ``body_habitus`` scales
    amplitude -- obesity attenuates, thin habitus exaggerates.

    ``cardiac_rotation_deg`` rotates the heart in the transverse plane
    (positive = counter-clockwise, moving the precordial transition toward
    V1). ``electrode_placement_error`` simulates the technical faults worth
    training a reader to catch: limb-lead reversals and high/low precordial
    placement, both of which produce internally consistent but wrong
    tracings.
    """

    age_years: float = 45.0
    sex: Literal["male", "female", "unspecified"] = "unspecified"
    height_cm: Optional[float] = None
    weight_kg: Optional[float] = None
    body_habitus: Literal["normal", "thin", "obese", "pregnant",
                          "barrel_chest"] = "normal"
    # positive = counter-clockwise rotation (transition moves toward V1)
    cardiac_rotation_deg: float = 0.0
    electrode_placement_error: Optional[
        Literal["none", "la_ra_swap", "high_precordial",
                "low_precordial", "ll_ra_swap", "v1v2_high"]] = "none"


@dataclass
class Intervals:
    """Any value left as None is derived from rate, age and sex."""
    pr_ms: Optional[float] = None       # overrides the AV node output
    qrs_ms: Optional[float] = None
    qt_ms: Optional[float] = None
    qtc_ms: Optional[float] = None      # preferred over qt_ms
    qtc_formula: Literal["bazett", "fridericia", "framingham",
                         "hodges"] = "bazett"
    p_duration_ms: Optional[float] = None
    qt_adaptation_tau_s: float = 90.0   # QT lags an RR change (real hysteresis)
    frontal_axis_deg: Optional[float] = None
    t_axis_deg: Optional[float] = None
    p_axis_deg: Optional[float] = None


@dataclass
class ConductionDefect:
    """Intraventricular conduction abnormalities.

    These act on the *activation sequence*, not on a drawn waveform, so
    combining ``rbbb`` with ``lafb`` produces genuine bifascicular block, and
    combining either with an infarct territory keeps the reciprocal changes
    and Q waves correct. ``rate_related`` makes the block appear only above
    ``rate_threshold``, giving rate-dependent aberrancy.
    """

    bundle_branch: Optional[
        Literal["none", "rbbb", "lbbb", "incomplete_rbbb", "incomplete_lbbb",
                "ivcd"]] = None
    fascicular: Optional[Literal["none", "lafb", "lpfb"]] = None
    rate_related: bool = False          # only manifest above a rate threshold
    rate_threshold: float = 110.0
    brugada_type: Optional[Literal[1, 2, 3]] = None
    epsilon_wave: bool = False          # ARVC
    osborn_j_wave: float = 0.0          # mV, hypothermia


@dataclass
class STTLesion:
    """One repolarisation abnormality. Several may be combined; their vectors
    add, so reciprocal changes and overlapping territories resolve
    automatically."""
    kind: Literal["st_elevation", "st_depression", "t_inversion",
                  "hyperacute_t", "flattening", "wellens_a", "wellens_b",
                  "de_winter", "pericarditis", "early_repolarisation",
                  "digitalis", "strain"] = "st_elevation"
    territory: Territory = "anterior"
    magnitude_mv: float = 0.20
    shape: STShape = "concave"
    culprit_artery: Optional[str] = None
    q_waves: float = 0.0        # 0..1 fraction of local activation force lost
    reciprocal_gain: float = 1.0
    t_magnitude_mv: Optional[float] = None
    evolution: Optional[Literal["hyperacute", "acute", "subacute",
                                "old"]] = None


@dataclass
class Electrolytes:
    """Serum electrolytes and digoxin effect.

    Potassium acts on repolarisation and, at higher levels, on conduction:
    peaked T waves give way to PR prolongation, P-wave loss, QRS widening and
    ultimately a sine wave, as a continuum rather than as discrete stages.
    Calcium moves the ST segment and hence the QT; magnesium modulates
    susceptibility to torsades. ``digoxin_effect`` (0-1) produces the sagging
    "reverse tick" ST depression.
    """

    potassium_mmol: float = 4.2
    calcium_mmol: float = 2.35          # total serum calcium
    magnesium_mmol: float = 0.9
    digoxin_effect: float = 0.0         # 0..1


@dataclass
class Hypertrophy:
    """Chamber enlargement, each 0-1 in severity.

    ``lvh``/``rvh`` scale and re-direct the ventricular vectors, so voltage
    criteria and the precordial pattern follow rather than being asserted.
    ``lae``/``rae`` alter the two atrial sub-vectors, producing P mitrale and
    P pulmonale respectively -- including the biphasic P in V1. ``strain``
    adds the secondary ST-T change that accompanies severe LVH, which is the
    finding most often confused with ischaemia; ``hcm`` gives the
    septal-dominant pattern with deep narrow lateral Q waves.
    """

    lvh: float = 0.0                    # 0..1 severity
    rvh: float = 0.0
    lae: float = 0.0
    rae: float = 0.0
    strain: bool = True                 # secondary ST-T change with severe LVH
    hcm: float = 0.0                    # septal-dominant pattern


@dataclass
class Preexcitation:
    """Ventricular pre-excitation over an accessory pathway (WPW).

    ``pathway`` sets where the bypass tract inserts, which determines the
    delta-wave axis and the pseudo-infarct pattern -- a left lateral pathway
    gives a positive delta in V1 and can mimic posterior infarction.
    ``delta_fraction`` (0-1) is the degree of fusion between the pathway and
    normal AV nodal conduction, so partial pre-excitation shortens PR and
    slurs the upstroke without fully widening the QRS.
    """

    present: bool = False
    pathway: Literal["left_lateral", "left_posteroseptal", "right_lateral",
                     "right_anteroseptal", "posteroseptal"] = "left_lateral"
    delta_fraction: float = 0.5         # degree of ventricular pre-excitation


@dataclass
class Pacemaker:
    """Cardiac pacing.

    ``mode`` is the standard NBG code (AAI, VVI, DDD, BiV). ``lead_site``
    determines the paced QRS morphology, since a paced beat is just an
    ectopic beat with a spike in front of it -- RV apical pacing is
    LBBB-shaped for the same reason an RV apical PVC is.
    ``capture_failure_prob`` produces spikes with no following complex,
    ``sensing_failure_prob`` produces spikes landing on intrinsic beats;
    both are the malfunctions worth having labelled examples of.
    """

    mode: Optional[Literal["none", "VVI", "AAI", "DDD", "BiV"]] = None
    base_rate: float = 60.0
    spike_mv: float = 0.9
    capture_failure_prob: float = 0.0
    sensing_failure_prob: float = 0.0
    lead_site: str = "rv_apex"


@dataclass
class ArtifactSpec:
    """All noise is injected at the *electrode* level, then propagated through
    the lead network, so an artefact on LA correctly appears in I, III, aVL and
    aVR but never in II."""
    motion: float = 0.0                 # 0..1 gross patient/vehicle motion
    baseline_wander_mv: float = 0.05
    respiration_rate: float = 14.0
    emg_uv: float = 12.0                # muscle tremor RMS
    tremor_hz: Optional[float] = None    # e.g. 5 for parkinsonian tremor
    powerline_uv: float = 8.0
    powerline_hz: float = 60.0
    white_uv: float = 6.0
    electrode_pop_per_min: float = 0.0
    loose_leads: Sequence[str] = ()      # e.g. ("RA", "V3")
    lead_off: Sequence[str] = ()
    cpr_rate: float = 0.0                # compressions/min, 0 = off
    cpr_depth_mv: float = 0.9
    transport_vibration: float = 0.0     # ambulance road noise
    ac_notch_applied: bool = False


@dataclass
class AcquisitionSpec:
    """How the machine records the signal.

    ``bandwidth`` matters clinically: ``monitor`` mode's 0.5 Hz high-pass
    measurably flattens ST segments relative to ``diagnostic``, which is the
    mechanism behind "the monitor showed 1 mm, the 12-lead showed 3 mm". You
    can generate matched pairs of the same underlying infarct through both
    filters. ``adc_bits`` makes quantisation visible at low bit depths,
    ``montage`` selects a preset lead set, and ``leads`` overrides it (extra
    leads V7-V9, V3R-V6R are available).
    """

    fs: float = 500.0
    duration_s: float = 10.0
    leads: Optional[Sequence[str]] = None   # default = standard 12
    montage: Literal["12lead", "3lead", "5lead", "ems3", "custom"] = "12lead"
    bandwidth: Literal["diagnostic", "monitor", "ambulatory",
                       "st_monitor", "none"] = "diagnostic"
    adc_bits: Optional[int] = None       # e.g. 12 -> quantisation visible
    adc_range_mv: float = 10.0
    calibration_mm_per_mv: float = 10.0
