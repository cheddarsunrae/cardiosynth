"""
Electrophysiological activation engine.

Nothing here knows what a waveform looks like. It produces a *sequence of
activations* -- when each chamber depolarises, by what route, and from where.
Morphology is derived from that downstream.

Design notes
------------
The engine is a small set of interacting elements, each with a refractory
period and (where relevant) an intrinsic escape rate:

    sinus node -> atrial myocardium -> AV node -> His-Purkinje -> ventricle

The AV node carries a *decremental recovery curve*

    AH = AH_min + gain * exp(-(recovery - ERP) / tau)

which is the single mechanism responsible for a surprising amount of emergent
behaviour:

  * Wenckebach periodicity falls out of it -- progressive PR lengthening,
    shortening RR, dropped beat, reset. It is never scripted.
  * The irregularly-irregular ventricular response of AF falls out of it,
    driven by Poisson-distributed fibrillatory wavefronts and concealed
    conduction.
  * Rate-dependent PR prolongation during atrial tachycardia is automatic.
  * Flutter conduction ratios (2:1, 4:1, variable) are automatic.

Complete heart block is modelled as two independent oscillators, so AV
dissociation, and the varying PR relationship that comes with it, emerges
rather than being drawn.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

__all__ = ["Activation", "AVNodeModel", "SinusModel", "EctopyModel",
           "ConductionEngine", "RhythmSpec"]

AtrialOrigin = Literal["sinus", "atrial_ectopic", "fib", "flutter",
                       "atrial_tach", "retrograde", "paced_a"]
VentOrigin = Literal["conducted", "junctional", "ventricular", "paced_v",
                     "fusion", "reentrant"]


# --------------------------------------------------------------------------


@dataclass
class Activation:
    """One depolarisation of one chamber."""
    t: float                                # s, onset of depolarisation
    chamber: Literal["atrium", "ventricle"]
    origin: str
    site: Optional[str] = None              # ventricular ectopic origin site
    aberrant: bool = False                  # rate-related BBB on this beat
    premature: bool = False
    fusion: float = 0.0                     # 0 = pure, 1 = fully the other src
    coupling: Optional[float] = None        # s, from previous same-chamber
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------


@dataclass
class SinusModel:
    """The sinus node as an oscillator with realistic cycle-length variation.

    ``hrv_sd_ms`` is beat-to-beat noise; ``rsa_amplitude_ms`` adds respiratory
    sinus arrhythmia at ``resp_rate``, which is what makes a young person's
    strip look convincingly alive. ``pause_probability`` produces sinus arrest
    / SA exit block, which then triggers escape beats downstream.
    """

    rate: float = 75.0                 # bpm
    hrv_sd_ms: float = 22.0            # short-term beat-to-beat variability
    rsa_amplitude_ms: float = 0.0      # respiratory sinus arrhythmia depth
    resp_rate: float = 14.0            # breaths/min, drives RSA
    irregularity: float = 0.0          # 0..1 extra chaotic variation
    pause_probability: float = 0.0     # sinus arrest / SA exit block
    pause_factor: float = 2.4          # pause length as multiple of the RR
    drift_ms: float = 0.0              # slow wandering of the cycle length


@dataclass
class AVNodeModel:
    """The AV node, as a decremental recovery curve.

        AH = ah_min + ah_gain * exp(-(recovery - ERP) / tau)

    This one equation is the source of most of the library's emergent rhythm
    behaviour. Longer ``tau`` and larger ``ah_gain`` relative to the drive
    cycle length produce Wenckebach; a long ``erp_ms`` with a fibrillating
    atrium produces a controlled ventricular response; a short one produces
    RVR. ``infranodal`` moves the block below the node, which is why Mobitz II
    drops beats without prior PR lengthening while Wenckebach cannot.
    """

    ah_min_ms: float = 68.0            # fastest possible nodal conduction
    ah_gain_ms: float = 90.0           # depth of the decremental curve
    tau_ms: float = 150.0              # recovery time constant
    erp_ms: float = 290.0              # effective refractory period
    erp_rate_adapt: float = 0.16       # ERP shortens with faster drive
    infranodal: Literal["normal", "mobitz2", "complete"] = "normal"
    infranodal_block_ratio: int = 2    # for mobitz2: conduct 1 of every N
    infranodal_block_prob: float = 0.0  # or block stochastically
    complete_block: bool = False
    va_conduction: bool = False        # retrograde conduction to the atria
    va_time_ms: float = 110.0

    def conduction_time(self, recovery_s: float, drive_cl_s: float) -> Optional[float]:
        """Return AH interval in seconds, or None if the impulse is blocked."""
        if self.complete_block or self.infranodal == "complete":
            return None
        erp = self.erp_ms * (1.0 - self.erp_rate_adapt *
                             (1.0 - min(drive_cl_s, 1.2) / 1.2))
        rec_ms = recovery_s * 1000.0
        if rec_ms <= erp:
            return None
        ah = self.ah_min_ms + self.ah_gain_ms * math.exp(
            -(rec_ms - erp) / max(self.tau_ms, 1.0))
        return ah / 1000.0


@dataclass
class EctopyModel:
    """Premature atrial and ventricular beats.

    ``pattern`` covers the named couplings (bigeminy, trigeminy, couplet,
    nsvt). ``pvc_sites`` selects the origin, which determines the QRS axis and
    bundle-branch morphology of the ectopic beat rather than being drawn
    separately -- an RV apical PVC is LBBB-shaped because the wavefront leaves
    from there. ``multifocal`` rotates through the sites.
    ``pac_aberrancy_erp_ms`` is the His-Purkinje ERP that produces Ashman
    aberrancy on short-coupled PACs after a long cycle.
    """

    pac_per_min: float = 0.0
    pvc_per_min: float = 0.0
    pattern: Literal["random", "bigeminy", "trigeminy", "quadrigeminy",
                     "couplet", "nsvt"] = "random"
    pvc_coupling_ms: float = 460.0
    pvc_coupling_jitter_ms: float = 40.0
    pvc_sites: tuple = ("rv_apex",)
    multifocal: bool = False
    r_on_t: bool = False               # allow very short coupling
    nsvt_beats: int = 5
    nsvt_rate: float = 170.0
    pac_coupling_ms: float = 480.0
    pac_aberrancy_erp_ms: float = 300.0   # His-Purkinje ERP -> Ashman's


@dataclass
class RhythmSpec:
    """Top-level description of the underlying rhythm."""
    name: str = "sinus"
    rate: Optional[float] = None       # meaning depends on `name`
    atrial_rate: Optional[float] = None
    regularity: float = 1.0            # 1.0 = perfectly regular, 0 = chaotic
    junctional_escape_rate: float = 42.0
    ventricular_escape_rate: float = 32.0
    vt_site: str = "rv_apex"
    polymorphic: bool = False
    torsades: bool = False


# --------------------------------------------------------------------------


class ConductionEngine:
    """Turns a RhythmSpec + element models into an Activation timeline."""

    ATRIAL_ERP = 0.20          # s
    VENTRICULAR_ERP = 0.26     # s
    HIS_ERP = 0.30             # s -- governs aberrancy (Ashman phenomenon)

    def __init__(self, rhythm: RhythmSpec, av: AVNodeModel, sinus: SinusModel,
                 ectopy: EctopyModel, rng: np.random.Generator):
        self.r = rhythm
        self.av = av
        self.sinus = sinus
        self.ect = ectopy
        self.rng = rng

    # ---------------- atrial source ----------------------------------

    def _atrial_times(self, duration: float) -> list[tuple[float, str]]:
        name = self.r.name
        out: list[tuple[float, str]] = []
        rng = self.rng

        if name in ("vfib", "asystole", "idioventricular", "avr",
                    "ventricular_tachycardia", "vtach", "paced_v"):
            # no organised atrial activity (or it is dissociated -- handled by
            # letting sinus continue for VT so capture/fusion can emerge)
            if name in ("ventricular_tachycardia", "vtach"):
                name = "sinus"
            else:
                return out

        if name == "fib" or name == "atrial_fibrillation":
            rate = self.r.atrial_rate or 480.0
            t = 0.0
            while t < duration:
                t += rng.exponential(60.0 / rate)
                out.append((t, "fib"))
            return out

        if name in ("flutter", "atrial_flutter"):
            rate = self.r.atrial_rate or 300.0
            cl = 60.0 / rate
            t = 0.0
            while t < duration:
                out.append((t, "flutter"))
                t += cl * (1.0 + 0.01 * rng.standard_normal())
            return out

        if name in ("junctional", "junctional_rhythm", "junctional_tach",
                    "accelerated_junctional"):
            return out           # atria activated retrogradely, if at all

        if name in ("atrial_tachycardia", "atach", "svt", "avnrt", "avrt"):
            rate = self.r.atrial_rate or self.r.rate or 170.0
            cl = 60.0 / rate
            t = 0.0
            src = "atrial_tach"
            while t < duration:
                out.append((t, src))
                t += cl * (1.0 + 0.004 * rng.standard_normal())
            return out

        # ---- sinus family, with HRV, RSA, wandering, pauses --------------
        s = self.sinus
        rate = self.r.rate or s.rate
        base_cl = 60.0 / max(rate, 15.0)
        t = 0.0
        drift = 0.0
        while t < duration:
            out.append((t, "sinus"))
            rsa = (s.rsa_amplitude_ms / 1000.0) * math.sin(
                2 * math.pi * s.resp_rate / 60.0 * t)
            drift += (s.drift_ms / 1000.0) * 0.1 * rng.standard_normal()
            jitter = (s.hrv_sd_ms / 1000.0) * rng.standard_normal()
            chaos = base_cl * s.irregularity * 0.45 * rng.standard_normal()
            reg = base_cl * (1.0 - self.r.regularity) * 0.30 * rng.standard_normal()
            cl = base_cl + rsa + jitter + chaos + reg + drift
            if s.pause_probability and rng.random() < s.pause_probability:
                cl = base_cl * s.pause_factor
            t += max(cl, 0.22)
        return out

    # ---------------- premature atrial beats -------------------------

    def _inject_pacs(self, atrial: list[tuple[float, str]],
                     duration: float) -> list[tuple[float, str]]:
        n = self.ect.pac_per_min
        if n <= 0 or not atrial:
            return atrial
        times = [t for t, _ in atrial]
        out = list(atrial)
        expected = n * duration / 60.0
        k = self.rng.poisson(expected)
        for _ in range(int(k)):
            i = int(self.rng.integers(0, len(times)))
            coupling = (self.ect.pac_coupling_ms / 1000.0) * (
                1.0 + 0.10 * self.rng.standard_normal())
            tp = times[i] + coupling
            if tp < duration:
                out.append((tp, "atrial_ectopic"))
        out.sort()
        # remove sinus beats that fall inside the post-PAC reset window
        cleaned: list[tuple[float, str]] = []
        last_ect = -9.0
        for t, src in out:
            if src == "atrial_ectopic":
                last_ect = t
                cleaned.append((t, src))
            else:
                if t - last_ect < self.ATRIAL_ERP:
                    continue
                cleaned.append((t, src))
        return cleaned

    # ---------------- main scheduler ---------------------------------

    def run(self, duration: float) -> list[Activation]:
        """Produce the Activation timeline for ``duration`` seconds."""
        rng = self.rng
        name = self.r.name
        acts: list[Activation] = []

        if name == "asystole":
            return acts

        if name in ("vfib", "ventricular_fibrillation"):
            return []          # no organised complexes; rendered as background

        atrial = self._inject_pacs(self._atrial_times(duration), duration)

        # planned ventricular ectopics ---------------------------------
        pvc_plan = self._plan_pvcs(atrial, duration)

        last_atrial_conducted = -9.0     # last impulse that entered the node
        last_his = -9.0                  # last output of the AV node
        last_vent = -9.0
        last_atrium = -9.0
        drive_cl = 60.0 / max(self.r.rate or self.sinus.rate, 20.0)
        infranodal_counter = 0

        vent_events: list[Activation] = []
        atrial_events: list[Activation] = []

        primary_vent = name in ("ventricular_tachycardia", "vtach",
                                "idioventricular", "avr", "paced_v",
                                "accelerated_idioventricular")

        # ---- atrial conduction pass ----------------------------------
        for t, src in atrial:
            if t - last_atrium < self.ATRIAL_ERP:
                continue          # atrium still refractory: impulse dies
            fib = src == "fib"
            if not fib:
                atrial_events.append(Activation(
                    t=t, chamber="atrium", origin=src,
                    premature=(src == "atrial_ectopic"),
                    coupling=(t - last_atrium) if last_atrium > -1 else None))
                last_atrium = t

            if primary_vent and name not in ("paced_v",):
                # AV dissociation: atria march on, ventricle driven elsewhere.
                # Conduction is still *attempted*, giving capture beats.
                pass

            recovery = t - last_his
            ah = self.av.conduction_time(recovery, drive_cl)
            if ah is None:
                continue
            # infranodal (His-Purkinje) gate
            if self.av.infranodal == "mobitz2":
                infranodal_counter += 1
                if infranodal_counter % max(self.av.infranodal_block_ratio, 2) == 0:
                    last_his = t + ah      # concealed into the His
                    continue
            if self.av.infranodal_block_prob and \
                    rng.random() < self.av.infranodal_block_prob:
                last_his = t + ah
                continue

            th = t + ah
            last_his = th
            tv = th + 0.030                      # His-to-ventricle
            if tv - last_vent < self.VENTRICULAR_ERP:
                continue
            aberrant = (th - last_his) < 0 or (
                (tv - last_vent) < self.HIS_ERP and last_vent > -1)
            vent_events.append(Activation(
                t=tv, chamber="ventricle", origin="conducted",
                aberrant=bool(aberrant),
                premature=(src == "atrial_ectopic"),
                coupling=(tv - last_vent) if last_vent > -1 else None,
                meta={"pr": tv - t, "atrial_t": t, "atrial_src": src}))
            last_vent = tv

        # ---- primary ventricular rhythms -----------------------------
        if primary_vent:
            if name in ("idioventricular",):
                vrate = self.r.rate or self.r.ventricular_escape_rate
            elif name in ("avr", "accelerated_idioventricular"):
                vrate = self.r.rate or 70.0
            else:
                vrate = self.r.rate or 170.0
            cl = 60.0 / vrate
            t = 0.30
            site = self.r.vt_site
            i = 0
            while t < duration:
                jitter = cl * 0.02 * (1 - self.r.regularity + 0.03) * rng.standard_normal()
                s = site
                if self.r.polymorphic or self.r.torsades:
                    s = f"__poly__{i}"
                vent_events.append(Activation(
                    t=t, chamber="ventricle",
                    origin="paced_v" if name == "paced_v" else "ventricular",
                    site=s, meta={"beat_index": i}))
                t += cl + jitter
                i += 1

        # ---- junctional / ventricular escape -------------------------
        vent_events.sort(key=lambda a: a.t)
        vent_events = self._insert_escapes(vent_events, duration, name)

        # ---- scheduled ectopy ----------------------------------------
        if pvc_plan:
            vent_events = self._merge_pvcs(vent_events, pvc_plan)

        # final refractory pass: an impulse arriving while the ventricle is
        # still refractory is concealed, whatever produced it
        deduped: list[Activation] = []
        for v in sorted(vent_events, key=lambda a: a.t):
            if deduped:
                prev = deduped[-1]
                # a re-entrant circuit is excitable at its own cycle length,
                # so consecutive beats from one ventricular focus may be
                # closer together than the ERP seen by an outside impulse
                erp = (0.185 if prev.origin in ("ventricular", "paced_v")
                       and v.origin == prev.origin else self.VENTRICULAR_ERP)
                if v.t - prev.t < erp:
                    continue
            deduped.append(v)
        vent_events = deduped

        # ---- retrograde atrial activation ----------------------------
        if self.av.va_conduction or name.startswith("junctional"):
            for v in vent_events:
                if v.origin in ("junctional", "ventricular") or \
                        name.startswith("junctional"):
                    ta = v.t + self.av.va_time_ms / 1000.0 * (
                        1.0 if v.origin == "ventricular" else 0.35) - 0.06
                    if all(abs(ta - a.t) > self.ATRIAL_ERP for a in atrial_events):
                        atrial_events.append(Activation(
                            t=ta, chamber="atrium", origin="retrograde"))

        acts = atrial_events + vent_events
        acts.sort(key=lambda a: a.t)
        self._mark_fusion(acts)
        return acts

    # ---------------- helpers ----------------------------------------

    def _insert_escapes(self, vent: list[Activation], duration: float,
                        name: str) -> list[Activation]:
        """Fill electrical silence with subsidiary pacemakers.

        Which pacemaker takes over is decided by where the block is: a nodal
        block leaves the junction available (narrow escape, 40-60), a block
        below the His does not (wide escape, 20-40). AV dissociation then
        appears by itself, because the atria and the escape focus are simply
        two oscillators that were never coupled."""
        if name in ("vfib", "asystole", "ventricular_fibrillation"):
            return vent

        infranodal_out = (self.av.infranodal == "complete" or
                          self.r.junctional_escape_rate <= 0)
        if infranodal_out:
            cl = 60.0 / max(self.r.ventricular_escape_rate, 8.0)
            origin, site = "ventricular", "lv_septal"
        else:
            cl = 60.0 / max(self.r.junctional_escape_rate, 10.0)
            origin, site = "junctional", None

        if name.startswith("junctional") or name == "accelerated_junctional":
            rate = self.r.rate or (
                60.0 if "accel" in name else
                100.0 if "tach" in name else self.r.junctional_escape_rate)
            cl = 60.0 / max(rate, 20.0)
            origin, site = "junctional", None
            vent = [v for v in vent
                    if v.meta.get("atrial_src") == "atrial_ectopic"]

        out = list(vent)
        times = sorted(v.t for v in out)
        t = 0.0
        for _ in range(20000):
            nxt = next((x for x in times if x > t + 1e-6), duration + 99.0)
            if nxt - t > cl:
                te = t + cl
                if te >= duration:
                    break
                out.append(Activation(t=te, chamber="ventricle",
                                      origin=origin, site=site))
                times.append(te)
                times.sort()
                t = te
            else:
                if nxt > duration:
                    break
                t = nxt
        out.sort(key=lambda a: a.t)
        return out

    def _plan_pvcs(self, atrial, duration) -> list[Activation]:
        e = self.ect
        if e.pvc_per_min <= 0 and e.pattern == "random":
            return []
        rng = self.rng
        sites = list(e.pvc_sites) or ["rv_apex"]
        plan: list[Activation] = []
        base = [t for t, _ in atrial] or list(np.arange(0, duration, 0.8))

        def coupling():
            c = (e.pvc_coupling_ms + e.pvc_coupling_jitter_ms *
                 rng.standard_normal()) / 1000.0
            if e.r_on_t:
                c *= 0.62
            return max(c, 0.20)

        if e.pattern in ("bigeminy", "trigeminy", "quadrigeminy"):
            n = {"bigeminy": 1, "trigeminy": 2, "quadrigeminy": 3}[e.pattern]
            for i, t in enumerate(base):
                if i % (n + 1) == n:
                    site = sites[int(rng.integers(len(sites)))] if e.multifocal else sites[0]
                    plan.append(Activation(t=t + coupling(), chamber="ventricle",
                                           origin="ventricular", site=site,
                                           premature=True))
        elif e.pattern in ("couplet", "nsvt"):
            k = max(int(rng.poisson(max(e.pvc_per_min, 1.0) * duration / 60.0)), 1)
            nb = 2 if e.pattern == "couplet" else e.nsvt_beats
            for _ in range(k):
                i = int(rng.integers(0, len(base)))
                t0 = base[i] + coupling()
                cl = 60.0 / (e.nsvt_rate if e.pattern == "nsvt" else 190.0)
                site = sites[0]
                for b in range(nb):
                    plan.append(Activation(t=t0 + b * cl, chamber="ventricle",
                                           origin="ventricular", site=site,
                                           premature=True))
        else:
            k = rng.poisson(e.pvc_per_min * duration / 60.0)
            for _ in range(int(k)):
                i = int(rng.integers(0, len(base)))
                site = sites[int(rng.integers(len(sites)))] if e.multifocal else sites[0]
                plan.append(Activation(t=base[i] + coupling(), chamber="ventricle",
                                       origin="ventricular", site=site,
                                       premature=True))
        return [p for p in plan if 0 < p.t < duration]

    def _merge_pvcs(self, vent: list[Activation],
                    pvcs: list[Activation]) -> list[Activation]:
        """Insert PVCs and remove conducted beats they render impossible,
        producing compensatory pauses without scripting them."""
        out = sorted(vent + pvcs, key=lambda a: a.t)
        kept: list[Activation] = []
        last = -9.0
        for a in out:
            if a.t - last < self.VENTRICULAR_ERP:
                if a.origin == "ventricular" and kept and \
                        kept[-1].origin == "conducted":
                    kept.pop()          # ectopic wins over the late sinus beat
                else:
                    continue
            kept.append(a)
            last = a.t
        return kept

    @staticmethod
    def _mark_fusion(acts: list[Activation], window: float = 0.06) -> None:
        """Two wavefronts arriving within `window` produce a fusion beat."""
        vs = [a for a in acts if a.chamber == "ventricle"]
        for i in range(len(vs) - 1):
            a, b = vs[i], vs[i + 1]
            if b.t - a.t < window and a.origin != b.origin:
                a.fusion = 1.0 - (b.t - a.t) / window
                a.meta["fused_with"] = b.origin
                b.meta["suppressed"] = True
