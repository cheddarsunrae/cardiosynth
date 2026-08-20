"""Top-level synthesis: activations -> dipole -> leads -> signal."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

import numpy as np

from . import artifact as _art
from .conduction import (Activation, AVNodeModel, ConductionEngine,
                         EctopyModel, RhythmSpec, SinusModel)
from .config import (AcquisitionSpec, ArtifactSpec, ConductionDefect,
                     Electrolytes, Hypertrophy, Intervals, Pacemaker, Patient,
                     Preexcitation, STTLesion)
from .demographics import normal_values, qt_from_qtc, qtc_from_qt
from .geometry import (LIMB_LEADS, PRECORDIAL_LEADS, frontal, lead_vectors,
                       unit)
from .morphology import (ST_SHAPES, Bump, Plateau, build_atrial, build_qrs,
                         build_repolarisation)
from .waves import gauss, ramp_plateau, skew_gauss

__all__ = ["ECG", "ECGSynthesizer", "MONTAGES"]

MONTAGES = {
    "12lead": LIMB_LEADS + PRECORDIAL_LEADS,
    "5lead": ["I", "II", "III", "aVR", "aVL", "aVF", "V1"],
    "3lead": ["I", "II", "III"],
    "ems3": ["II"],
}

_LIMB_SWAP = {
    "la_ra_swap": {"I": ("I", -1), "II": ("III", 1), "III": ("II", 1),
                   "aVR": ("aVL", 1), "aVL": ("aVR", 1), "aVF": ("aVF", 1)},
    "ll_ra_swap": {"I": ("II", -1), "II": ("I", -1), "III": ("III", -1),
                   "aVR": ("aVF", 1), "aVL": ("aVL", 1), "aVF": ("aVR", 1)},
}


@dataclass
class ECG:
    """A finished recording plus its ground truth.

    Attributes
    ----------
    signal : ndarray (n_leads, n_samples), millivolts.
    leads : lead names, in the same order as the rows of ``signal``.
    fs : sampling rate, Hz.
    beats : one dict per beat, the per-beat ground truth. Keys include
        ``t`` (QRS onset, s), ``label`` (N/V/A/P/F/E), ``origin``,
        ``rr``, ``pr_ms``, ``qrs_ms``, ``qt_ms``, ``qtc_ms``,
        ``premature``, ``aberrant``, ``fusion``, ``site``,
        ``j_point_t``, ``t_offset_t``.
    vcg : ndarray (3, n_samples), the underlying dipole in
        (x=left, y=inferior, z=posterior). Every lead is a projection of
        this, so it is the most faithful object in the recording.
    meta : the resolved parameters actually used (rhythm name, patient,
        acquisition, lesion list), for reproducibility.
    """

    signal: np.ndarray                  # (n_leads, n_samples), mV
    leads: list[str]
    fs: float
    beats: list[dict] = field(default_factory=list)
    vcg: Optional[np.ndarray] = None    # (3, n_samples)
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        """Length of the recording in seconds."""
        return self.signal.shape[1] / self.fs

    def lead(self, name: str) -> np.ndarray:
        """Return one lead by name, e.g. ``ecg.lead("V4")``."""
        return self.signal[self.leads.index(name)]

    def to_dataframe(self):
        """Return a pandas DataFrame with a ``time_s`` column plus one column
        per lead. Requires pandas."""
        import pandas as pd
        t = np.arange(self.signal.shape[1]) / self.fs
        return pd.DataFrame({"time_s": t,
                             **{n: self.signal[i] for i, n in enumerate(self.leads)}})

    def save_npz(self, path):
        """Save signal, fs, lead names and VCG to a compressed ``.npz``."""
        np.savez_compressed(path, signal=self.signal, fs=self.fs,
                            leads=np.array(self.leads), vcg=self.vcg)

    def measurements(self) -> dict:
        """Population summary of the ground-truth per-beat measurements."""
        def med(k):
            v = [b[k] for b in self.beats if b.get(k) is not None]
            return float(np.median(v)) if v else None
        rr = [b["rr"] for b in self.beats if b.get("rr")]
        return {
            "rate_bpm": float(60.0 / np.median(rr)) if rr else None,
            "pr_ms": med("pr_ms"), "qrs_ms": med("qrs_ms"),
            "qt_ms": med("qt_ms"), "qtc_ms": med("qtc_ms"),
            "n_beats": len(self.beats),
            "n_pvc": sum(1 for b in self.beats if b["label"] == "V"),
            "n_pac": sum(1 for b in self.beats if b.get("premature")
                         and b["label"] != "V"),
            "rhythm": self.meta.get("rhythm"),
        }


class ECGSynthesizer:
    """Assemble a full recording from a set of physiological descriptions."""

    def __init__(self, *,
                 patient: Patient | None = None,
                 rhythm: RhythmSpec | None = None,
                 av: AVNodeModel | None = None,
                 sinus: SinusModel | None = None,
                 ectopy: EctopyModel | None = None,
                 intervals: Intervals | None = None,
                 defect: ConductionDefect | None = None,
                 hypertrophy: Hypertrophy | None = None,
                 preexcitation: Preexcitation | None = None,
                 electrolytes: Electrolytes | None = None,
                 pacemaker: Pacemaker | None = None,
                 lesions: Sequence[STTLesion] = (),
                 artifact: ArtifactSpec | None = None,
                 acquisition: AcquisitionSpec | None = None,
                 seed: Optional[int] = None):
        self.patient = patient or Patient()
        self.rhythm = rhythm or RhythmSpec()
        self.intervals = intervals or Intervals()
        self.defect = defect or ConductionDefect()
        self.hyper = hypertrophy or Hypertrophy()
        self.preexc = preexcitation or Preexcitation()
        self.electro = electrolytes or Electrolytes()
        self.pacer = pacemaker or Pacemaker()
        self.lesions = list(lesions)
        self.artifact = artifact or ArtifactSpec()
        self.acq = acquisition or AcquisitionSpec()
        self.rng = np.random.default_rng(seed)

        self.norm = normal_values(self.patient.age_years, self.patient.sex,
                                  self.patient.body_habitus)
        self.sinus = sinus or SinusModel(rate=self.norm["rate"],
                                         rsa_amplitude_ms=self._default_rsa())
        self.av = av or AVNodeModel(
            ah_min_ms=self.norm["pr_ms"] - 30.0, ah_gain_ms=55.0)
        if self.intervals.pr_ms is not None:
            self.av = replace(self.av, ah_min_ms=self.intervals.pr_ms - 30.0,
                              ah_gain_ms=min(self.av.ah_gain_ms, 25.0))
        self.ectopy = ectopy or EctopyModel()
        self._apply_juvenile_pattern()

    # ------------------------------------------------------------------

    def _default_rsa(self) -> float:
        a = self.patient.age_years
        return float(np.interp(a, [0, 5, 20, 40, 70, 90],
                               [18, 45, 60, 35, 15, 8]))

    def _apply_juvenile_pattern(self) -> None:
        """Right precordial T inversion and RV dominance in children."""
        j = self.norm["juvenile_t"]
        if j > 0.05:
            self.lesions = list(self.lesions) + [STTLesion(
                kind="t_inversion", territory="anteroseptal",
                t_magnitude_mv=0.22 * j, magnitude_mv=0.0)]
        if self.norm["rv_force"] > 0.02:
            self.hyper = replace(self.hyper,
                                 rvh=max(self.hyper.rvh,
                                         self.norm["rv_force"] * 0.9),
                                 strain=self.hyper.strain and
                                 self.norm["rv_force"] < 0.3)

    # ------------------------------------------------------------------

    def _lead_set(self) -> list[str]:
        if self.acq.leads:
            return list(self.acq.leads)
        return list(MONTAGES.get(self.acq.montage, MONTAGES["12lead"]))

    def _lead_vectors(self) -> dict[str, np.ndarray]:
        vs = 0.0
        rot = self.patient.cardiac_rotation_deg
        err = self.patient.electrode_placement_error
        if err == "high_precordial" or err == "v1v2_high":
            vs = -0.22
        elif err == "low_precordial":
            vs = 0.20
        if self.patient.body_habitus == "obese":
            rot -= 12.0            # horizontal heart
        elif self.patient.body_habitus in ("thin", "barrel_chest"):
            rot += 10.0
        return lead_vectors(rotation_deg=rot, vertical_shift=vs,
                            include_extra=True)

    # ------------------------------------------------------------------

    def synthesize(self) -> ECG:
        """Run the full pipeline and return an :class:`ECG`.

        Conduction engine -> per-beat morphology -> dipole trajectory ->
        projection onto lead vectors -> electrode artifact -> bandwidth
        filtering and quantisation.
        """
        fs = self.acq.fs
        dur = self.acq.duration_s
        n = int(round(fs * dur))
        t = np.arange(n) / fs
        m = np.zeros((3, n))

        engine = ConductionEngine(self.rhythm, self.av, self.sinus,
                                  self.ectopy, self.rng)
        acts = engine.run(dur)

        self._render_background(m, t, fs)
        beats = self._render_beats(m, t, fs, acts)
        self._respiratory_rotation(m, t)

        L = self._lead_vectors()
        leads = self._lead_set()
        sig = np.zeros((len(leads), n))
        for i, name in enumerate(leads):
            if name not in L:
                raise KeyError(f"unknown lead {name!r}")
            sig[i] = L[name] @ m

        # pacing spikes bypass the dipole model: they are a stimulus artifact
        self._add_pacing_spikes(sig, leads, fs, beats)

        sig = self._apply_placement_error(sig, leads)

        en = _art.electrode_noise(self.artifact, fs, n, self.rng)
        ln = _art.to_lead_noise(en, leads)
        for i, name in enumerate(leads):
            if name in ln:
                sig[i] += ln[name]

        if self.acq.bandwidth != "none":
            sig = _art.apply_bandwidth(sig, fs, self.acq.bandwidth)
        if self.acq.adc_bits:
            sig = _art.quantise(sig, self.acq.adc_bits, self.acq.adc_range_mv)

        return ECG(signal=sig, leads=leads, fs=fs, beats=beats, vcg=m,
                   meta={"rhythm": self.rhythm.name,
                         "patient": vars(self.patient),
                         "normals": self.norm,
                         "bandwidth": self.acq.bandwidth})

    # ------------------------------------------------------------------

    def _render_background(self, m, t, fs) -> None:
        """Continuous, non-beat atrial activity and VF."""
        name = self.rhythm.name
        rng = self.rng
        if name in ("fib", "atrial_fibrillation"):
            coarse = 1.0 if (self.rhythm.atrial_rate or 480) < 450 else 0.55
            d = unit([-0.35, 0.45, -0.82])         # best seen in V1
            f = np.zeros(len(t))
            for k in range(6):
                fq = rng.uniform(5.0, 9.5)
                f += rng.uniform(0.4, 1.0) * np.sin(
                    2 * np.pi * fq * t + rng.uniform(0, 6.28))
            f *= (0.055 * coarse) / (np.std(f) + 1e-9) * 1.4
            m += np.outer(d, f)
        elif name in ("flutter", "atrial_flutter"):
            rate = self.rhythm.atrial_rate or 300.0
            ph = (t * rate / 60.0) % 1.0
            saw = 2.0 * ph - 1.0
            saw = -(saw + 0.35 * np.sin(2 * np.pi * ph))
            d = unit(frontal(-92.0, z=-0.25))       # negative in II/III/aVF
            m += np.outer(d, saw * 0.13)
        elif name in ("vfib", "ventricular_fibrillation"):
            n = len(t)
            amp = 0.85 * np.exp(-t / max(self.acq.duration_s * 2.2, 1.0))
            for k in range(4):
                fq = rng.uniform(3.5, 7.5)
                ph = np.cumsum(rng.standard_normal(n)) / fs * 2.4
                d = unit(rng.standard_normal(3))
                m += np.outer(d, amp * rng.uniform(0.5, 1.0) *
                              np.sin(2 * np.pi * fq * t + ph))

    def _respiratory_rotation(self, m, t) -> None:
        """The heart swings and rotates with each breath, modulating QRS
        amplitude -- the physiological origin of respirophasic amplitude
        variation (and a confounder for electrical alternans)."""
        depth = 0.055 + 0.09 * self.artifact.motion
        f = self.artifact.respiration_rate / 60.0
        a = depth * np.sin(2 * np.pi * f * t)
        ca, sa = np.cos(a), np.sin(a)
        x, y, z = m
        m[0] = ca * x - sa * z
        m[2] = sa * x + ca * z
        m *= (1.0 + 0.5 * depth * np.sin(2 * np.pi * f * t + 0.6))

    # ------------------------------------------------------------------

    def _render_beats(self, m, t, fs, acts) -> list[dict]:
        beats: list[dict] = []
        vent = [a for a in acts if a.chamber == "ventricle"
                and not a.meta.get("suppressed")]
        atr = [a for a in acts if a.chamber == "atrium"]
        amp = self.norm["amp_scale"]

        # ---- atrial complexes ---------------------------------------
        p_dur = (self.intervals.p_duration_ms or self.norm["p_duration_ms"]) / 1000.0
        p_axis = self.intervals.p_axis_deg or self.norm["p_axis_deg"]
        for a in atr:
            pm = build_atrial(a.origin, self.hyper, p_axis, p_dur,
                              self.electro.potassium_mmol, amp)
            self._stamp(m, t, fs, pm, a.t)

        # ---- ventricular complexes ----------------------------------
        # seed the QT-adaptation memory from the actual ventricular rate of
        # this strip, not the sinus set-point: a strip is a steady state, and
        # in complete block the ventricle has been slow for a long time
        vt = [a.t for a in vent]
        if len(vt) >= 3:
            rr_eff = float(np.median(np.diff(vt)))
        else:
            rr_eff = 60.0 / max(self.rhythm.rate or self.sinus.rate, 25.0)
        prev = None
        for a in vent:
            rr = (a.t - prev) if prev is not None else rr_eff
            prev = a.t
            # QT hysteresis: repolarisation lags an abrupt rate change
            alpha = 1.0 - np.exp(-max(rr, 0.2) /
                                 max(self.intervals.qt_adaptation_tau_s, 1.0))
            rr_eff += (rr - rr_eff) * alpha

            high_rate = (60.0 / max(rr, 0.15)) > self.defect.rate_threshold
            axis = self.intervals.frontal_axis_deg
            if axis is None:
                axis = self.norm["axis_deg"]
            qrs_ms = self.intervals.qrs_ms or self.norm["qrs_ms"]

            beat = build_qrs(activation=a, patient=self.patient,
                             defect=self.defect, hyper=self.hyper,
                             preexc=self.preexc, intervals=self.intervals,
                             axis_deg=axis, qrs_ms=qrs_ms, amp_scale=amp,
                             lesions=self.lesions,
                             k_mmol=self.electro.potassium_mmol,
                             high_rate=high_rate)

            qt = self._qt_for(rr_eff, beat, a)
            disc = self._discordance(a, beat)
            build_repolarisation(qrs=beat, qrs_end=beat.qrs_duration, qt=qt,
                                 t_axis_deg=(self.intervals.t_axis_deg or
                                             self.norm["t_axis_deg"]),
                                 amp_scale=amp, lesions=self.lesions,
                                 electro=self.electro, hyper=self.hyper,
                                 defect=self.defect, beat_label=beat.label,
                                 discordance=disc)
            if self.norm["j_point_mv"] > 0.03 and not self.lesions:
                beat.plateaus.append(Plateau(
                    t0=beat.qrs_duration, t_rise=0.012,
                    t_hold=max((beat.t_onset or 0) - beat.qrs_duration, 0.01),
                    t_fall=0.03, amp=self.norm["j_point_mv"],
                    direction=unit(frontal(45.0, z=-0.55)), shape="concave"))

            self._stamp(m, t, fs, beat, a.t)

            pr = None
            if (a.origin == "conducted" and "atrial_t" in a.meta
                    and a.meta.get("atrial_src") != "fib"):
                pr = (a.t - a.meta["atrial_t"]) * 1000.0
            beats.append({
                "t": float(a.t), "label": beat.label, "origin": a.origin,
                "site": a.site, "rr": float(rr) if prev is not None else None,
                "pr_ms": pr, "qrs_ms": float(beat.qrs_duration * 1000.0),
                "qt_ms": float(qt * 1000.0),
                "qtc_ms": float(qtc_from_qt(qt * 1000.0, rr,
                                            self.intervals.qtc_formula)),
                "premature": bool(a.premature),
                "aberrant": bool(a.aberrant),
                "fusion": float(a.fusion),
                "j_point_t": float(a.t + beat.qrs_duration),
                "t_offset_t": float(a.t + (beat.t_offset or qt)),
            })
        return beats

    def _qt_for(self, rr_eff: float, beat, a) -> float:
        iv = self.intervals
        if iv.qt_ms is not None:
            qt = iv.qt_ms / 1000.0
        else:
            qtc = iv.qtc_ms or self.norm["qtc_ms"]
            qt = qt_from_qtc(qtc, rr_eff, iv.qtc_formula) / 1000.0
        # electrolyte effects on repolarisation duration
        ca = self.electro.calcium_mmol
        qt *= 1.0 + np.clip((2.35 - ca) * 0.16, -0.22, 0.35)
        if self.electro.potassium_mmol < 3.2:
            qt *= 1.0 + 0.10 * min((3.2 - self.electro.potassium_mmol) / 1.2, 1.2)
        if a.origin in ("ventricular", "paced_v"):
            qt *= 1.12
        return float(max(qt, beat.qrs_duration + 0.09))

    def _discordance(self, a, beat) -> float:
        """How strongly repolarisation should follow the terminal QRS."""
        d = 0.0
        bb = self.defect.bundle_branch or "none"
        if a.origin in ("ventricular", "paced_v"):
            d = 0.92
        elif a.aberrant:
            d = 0.65
        elif bb == "lbbb":
            d = 0.88
        elif bb == "rbbb":
            d = 0.72
        elif bb in ("incomplete_rbbb", "incomplete_lbbb", "ivcd"):
            d = 0.40
        if self.preexc.present:
            d = max(d, 0.55 * self.preexc.delta_fraction + 0.25)
        if self.hyper.lvh > 0.55 and self.hyper.strain:
            d = max(d, 0.45 + 0.4 * self.hyper.lvh)
        return float(np.clip(d, 0.0, 0.95))

    # ------------------------------------------------------------------

    @staticmethod
    def _stamp(m, t, fs, morph, t0: float) -> None:
        n = m.shape[1]
        for b in morph.bumps:
            c = t0 + b.t
            half = 6.0 * b.sigma
            i0 = max(int((c - half) * fs), 0)
            i1 = min(int((c + half) * fs) + 1, n)
            if i1 <= i0:
                continue
            w = skew_gauss(t[i0:i1], c, b.sigma, b.skew) * b.amp
            m[:, i0:i1] += np.outer(unit(b.direction), w)
        for p in morph.plateaus:
            c0 = t0 + p.t0
            c1 = c0 + p.t_rise + p.t_hold + p.t_fall
            i0 = max(int(c0 * fs), 0)
            i1 = min(int(c1 * fs) + 1, n)
            if i1 <= i0:
                continue
            seg = t[i0:i1]
            env = ramp_plateau(seg, c0, p.t_rise, p.t_hold, p.t_fall)
            x = np.clip((seg - c0) / max(c1 - c0, 1e-6), 0.0, 1.0)
            shape = ST_SHAPES.get(p.shape, ST_SHAPES["horizontal"])(x)
            m[:, i0:i1] += np.outer(unit(p.direction), env * shape * p.amp)

    def _add_pacing_spikes(self, sig, leads, fs, beats) -> None:
        if not any(b["origin"] == "paced_v" for b in beats):
            return
        amp = self.pacer.spike_mv
        w = max(int(0.002 * fs), 1)
        for b in beats:
            if b["origin"] != "paced_v":
                continue
            i = int(b["t"] * fs) - w
            if i < 0:
                continue
            for j, name in enumerate(leads):
                g = 1.0 if name in ("V1", "V2", "III", "aVF", "II") else 0.6
                sig[j, i:i + w] += amp * g * (1 if name != "aVR" else -1)

    def _apply_placement_error(self, sig, leads):
        err = self.patient.electrode_placement_error
        if err not in _LIMB_SWAP:
            return sig
        table = _LIMB_SWAP[err]
        out = sig.copy()
        idx = {n: i for i, n in enumerate(leads)}
        for name, (src, sgn) in table.items():
            if name in idx and src in idx:
                out[idx[name]] = sgn * sig[idx[src]]
        return out
