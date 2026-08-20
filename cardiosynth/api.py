"""Convenience layer: one-call generation and named clinical scenarios."""
from __future__ import annotations

from dataclasses import replace
from typing import Optional, Sequence

from .conduction import AVNodeModel, EctopyModel, RhythmSpec, SinusModel
from .config import (AcquisitionSpec, ArtifactSpec, ConductionDefect,
                     Electrolytes, Hypertrophy, Intervals, Pacemaker, Patient,
                     Preexcitation, STTLesion)
from .synth import ECG, ECGSynthesizer

__all__ = ["simulate", "SCENARIOS", "scenario"]


def simulate(rhythm: str = "sinus", rate: float | None = None, *,
             age: float = 45.0, sex: str = "unspecified",
             duration: float = 10.0, fs: float = 500.0,
             montage: str = "12lead", leads: Optional[Sequence[str]] = None,
             regularity: float = 1.0,
             motion: float = 0.0,
             seed: Optional[int] = None,
             **kw) -> ECG:
    """Generate a recording.

    Everything past the common arguments is passed through as keyword blocks:
    `intervals=`, `defect=`, `hypertrophy=`, `lesions=`, `electrolytes=`,
    `av=`, `ectopy=`, `sinus=`, `artifact=`, `preexcitation=`, `pacemaker=`,
    `patient=`.
    """
    patient = kw.pop("patient", None) or Patient(age_years=age, sex=sex)
    art = kw.pop("artifact", None) or ArtifactSpec()
    if motion:
        art = replace(art, motion=motion,
                      emg_uv=max(art.emg_uv, 10.0 + 30.0 * motion),
                      baseline_wander_mv=max(art.baseline_wander_mv,
                                             0.05 + 0.25 * motion))
    acq = kw.pop("acquisition", None) or AcquisitionSpec(
        fs=fs, duration_s=duration, montage=montage, leads=leads)
    atrial_rate = kw.pop("atrial_rate", None)
    r = kw.pop("rhythm_spec", None)
    if r is None:
        if isinstance(rhythm, RhythmSpec):
            r = rhythm
            if rate is not None:
                r = replace(r, rate=rate)
            if atrial_rate is not None:
                r = replace(r, atrial_rate=atrial_rate)
        else:
            r = RhythmSpec(name=rhythm, rate=rate, regularity=regularity,
                           atrial_rate=atrial_rate)
    return ECGSynthesizer(patient=patient, rhythm=r, artifact=art,
                          acquisition=acq, seed=seed, **kw).synthesize()


# --------------------------------------------------------------------------
# scenarios: shorthand for well-known presentations. Each is only a bundle of
# ordinary parameters -- there is no special-case code path behind any of them.
# --------------------------------------------------------------------------

SCENARIOS = {
    "normal": dict(),

    "inferior_stemi": dict(
        rhythm="sinus", rate=54,
        lesions=[STTLesion(kind="st_elevation", territory="inferior",
                           culprit_artery="rca", magnitude_mv=0.32,
                           shape="convex", evolution="hyperacute"),
                 STTLesion(kind="st_elevation", territory="right_ventricle",
                           magnitude_mv=0.12, shape="convex")],
        av=AVNodeModel(ah_min_ms=170.0, ah_gain_ms=140.0, erp_ms=320.0)),

    "anterior_stemi": dict(
        rhythm="sinus", rate=98,
        lesions=[STTLesion(kind="st_elevation", territory="anterior",
                           culprit_artery="lad", magnitude_mv=0.42,
                           shape="tombstone", q_waves=0.55,
                           evolution="acute")]),

    "lateral_stemi": dict(
        rhythm="sinus", rate=88,
        lesions=[STTLesion(kind="st_elevation", territory="high_lateral",
                           culprit_artery="d1", magnitude_mv=0.26,
                           shape="convex")]),

    "posterior_mi": dict(
        rhythm="sinus", rate=76,
        lesions=[STTLesion(kind="st_elevation", territory="posterior",
                           culprit_artery="lcx", magnitude_mv=0.28,
                           shape="horizontal")]),

    "nstemi": dict(
        rhythm="sinus", rate=104,
        lesions=[STTLesion(kind="st_depression", territory="subendocardial",
                           magnitude_mv=0.22, shape="downsloping"),
                 STTLesion(kind="t_inversion", territory="lateral",
                           t_magnitude_mv=0.30)]),

    "de_winter": dict(
        rhythm="sinus", rate=96,
        lesions=[STTLesion(kind="de_winter", territory="anteroseptal",
                           culprit_artery="lad", magnitude_mv=0.22)]),

    "wellens": dict(
        rhythm="sinus", rate=72,
        lesions=[STTLesion(kind="wellens_a", territory="anteroseptal",
                           culprit_artery="lad")]),

    "pericarditis": dict(
        rhythm="sinus", rate=98,
        lesions=[STTLesion(kind="pericarditis", territory="pericardial",
                           magnitude_mv=0.16, shape="concave")]),

    "hyperkalemia": dict(
        rhythm="sinus", rate=64,
        electrolytes=Electrolytes(potassium_mmol=7.4)),

    "hypokalemia": dict(
        rhythm="sinus", rate=88,
        electrolytes=Electrolytes(potassium_mmol=2.5)),

    "afib_rvr": dict(rhythm="fib", atrial_rate=520,
                     av=AVNodeModel(erp_ms=230.0, ah_gain_ms=60.0,
                                    tau_ms=110.0)),

    "afib_controlled": dict(rhythm="fib", atrial_rate=480,
                            av=AVNodeModel(erp_ms=560.0, ah_gain_ms=90.0,
                                           tau_ms=200.0)),

    "flutter_2to1": dict(rhythm="flutter", atrial_rate=300,
                         av=AVNodeModel(erp_ms=235.0)),

    "wenckebach": dict(
        rhythm="sinus", rate=84,
        sinus=SinusModel(rate=84, hrv_sd_ms=6.0, rsa_amplitude_ms=8.0),
        av=AVNodeModel(ah_min_ms=130.0, ah_gain_ms=300.0, tau_ms=220.0,
                       erp_ms=380.0)),

    "mobitz_ii": dict(
        rhythm="sinus", rate=76,
        av=AVNodeModel(ah_min_ms=170.0, ah_gain_ms=20.0,
                       infranodal="mobitz2", infranodal_block_ratio=3),
        defect=ConductionDefect(bundle_branch="rbbb", fascicular="lafb")),

    "complete_heart_block": dict(
        rhythm=RhythmSpec(name="sinus", rate=84,
                          ventricular_escape_rate=34,
                          junctional_escape_rate=0.0),
        av=AVNodeModel(complete_block=True, infranodal="complete")),

    "vt_monomorphic": dict(rhythm="ventricular_tachycardia", rate=176,
                           rhythm_spec=RhythmSpec(name="ventricular_tachycardia",
                                                  rate=176, vt_site="lv_apex")),

    "torsades": dict(
        rhythm="ventricular_tachycardia", rate=240,
        rhythm_spec=RhythmSpec(name="ventricular_tachycardia", rate=240,
                               polymorphic=True, torsades=True),
        intervals=Intervals(qtc_ms=560)),

    "vfib": dict(rhythm="vfib"),

    "asystole_with_cpr": dict(
        rhythm="asystole",
        artifact=ArtifactSpec(cpr_rate=110, cpr_depth_mv=0.8, emg_uv=25)),

    # AVNRT: the re-entrant circuit sits inside the node, so the node itself
    # must be able to conduct at the tachycardia cycle length
    "svt": dict(rhythm="svt", rate=186,
                rhythm_spec=RhythmSpec(name="svt", atrial_rate=186),
                av=AVNodeModel(ah_min_ms=58.0, ah_gain_ms=30.0, tau_ms=90.0,
                               erp_ms=175.0, va_conduction=True,
                               va_time_ms=60.0)),

    "wpw": dict(rhythm="sinus", rate=72,
                preexcitation=Preexcitation(present=True,
                                            pathway="left_lateral",
                                            delta_fraction=0.6)),

    "lbbb": dict(rhythm="sinus", rate=74,
                 defect=ConductionDefect(bundle_branch="lbbb")),

    "rbbb": dict(rhythm="sinus", rate=74,
                 defect=ConductionDefect(bundle_branch="rbbb")),

    "bifascicular": dict(
        rhythm="sinus", rate=70,
        defect=ConductionDefect(bundle_branch="rbbb", fascicular="lafb")),

    "lvh_strain": dict(rhythm="sinus", rate=68,
                       hypertrophy=Hypertrophy(lvh=0.85, lae=0.6, strain=True)),

    "brugada": dict(rhythm="sinus", rate=70,
                    defect=ConductionDefect(brugada_type=1)),

    "hypothermia": dict(rhythm="sinus", rate=44,
                        defect=ConductionDefect(osborn_j_wave=0.28),
                        intervals=Intervals(qtc_ms=500),
                        artifact=ArtifactSpec(tremor_hz=6.0, emg_uv=30)),

    "paced_vvi": dict(rhythm="paced_v", rate=70,
                      pacemaker=Pacemaker(mode="VVI", base_rate=70)),

    "pvc_bigeminy": dict(rhythm="sinus", rate=72,
                         ectopy=EctopyModel(pattern="bigeminy",
                                            pvc_sites=("rv_apex",))),

    "nsvt": dict(rhythm="sinus", rate=84,
                 ectopy=EctopyModel(pattern="nsvt", pvc_per_min=6,
                                    nsvt_beats=6, nsvt_rate=180)),

    "pediatric_normal": dict(rhythm="sinus", age=2.0),
    "neonate_normal": dict(rhythm="sinus", age=0.02),
}


def scenario(name: str, **overrides) -> ECG:
    """Generate a named scenario, with any keyword overridden."""
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; known: {sorted(SCENARIOS)}")
    kw = dict(SCENARIOS[name])
    kw.update(overrides)
    return simulate(**kw)
