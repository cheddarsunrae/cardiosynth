"""Bulk generation and export.

The per-beat ground truth the synthesiser already carries (activation origin,
PR, QRS, QT, fusion fraction, J-point and T-offset times) is the reason to
generate rather than collect: every sample is perfectly labelled, including
the labels a human annotator would disagree about.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from .api import SCENARIOS, scenario, simulate
from .config import ArtifactSpec, Patient
from .synth import ECG

__all__ = ["to_csv", "to_wfdb", "write_annotations", "generate_dataset",
           "randomise_patient", "randomise_artifact"]


def to_csv(ecg: ECG, path: str | Path) -> Path:
    """Write the recording as CSV: a ``time_s`` column plus one per lead."""
    path = Path(path)
    t = np.arange(ecg.signal.shape[1]) / ecg.fs
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s"] + ecg.leads)
        for i in range(len(t)):
            w.writerow([f"{t[i]:.4f}"] + [f"{v:.5f}" for v in ecg.signal[:, i]])
    return path


def to_wfdb(ecg: ECG, record_name: str, directory: str | Path = ".",
            gain: float = 1000.0) -> Path:
    """Write a WFDB-format record (.hea/.dat) without requiring the wfdb
    package: 16-bit signed, one gain for all channels."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dat = directory / f"{record_name}.dat"
    hea = directory / f"{record_name}.hea"
    x = np.clip(np.round(ecg.signal * gain), -32768, 32767).astype("<i2")
    x.T.tofile(dat)
    n = ecg.signal.shape[1]
    lines = [f"{record_name} {len(ecg.leads)} {ecg.fs:g} {n}"]
    for i, lead in enumerate(ecg.leads):
        lines.append(f"{dat.name} 16 {gain:g}/mV 16 0 {int(x[i, 0])} 0 0 {lead}")
    for k, v in ecg.measurements().items():
        lines.append(f"# {k}: {v}")
    hea.write_text("\n".join(lines) + "\n")
    return hea


def write_annotations(ecg: ECG, path: str | Path) -> Path:
    """Write the full ground truth as JSON: resolved parameters, summary
    measurements, and the per-beat record list."""
    path = Path(path)
    payload = {"fs": ecg.fs, "leads": ecg.leads,
               "measurements": ecg.measurements(),
               "meta": _jsonable(ecg.meta), "beats": ecg.beats}
    path.write_text(json.dumps(payload, indent=2, default=_jsonable))
    return path


def _jsonable(o):
    if is_dataclass(o) and not isinstance(o, type):
        return asdict(o)
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    return str(o)


# --------------------------------------------------------------------------


def randomise_patient(rng: np.random.Generator) -> Patient:
    """Draw a plausible patient (age, sex, habitus, cardiac rotation, and an
    occasional electrode misplacement) for dataset augmentation."""
    return Patient(
        age_years=float(np.clip(rng.gamma(6.0, 9.0), 0.02, 95)),
        sex=str(rng.choice(["male", "female"])),
        body_habitus=str(rng.choice(
            ["normal", "thin", "obese", "barrel_chest"], p=[.6, .15, .2, .05])),
        cardiac_rotation_deg=float(rng.normal(0, 12)),
        electrode_placement_error=str(rng.choice(
            ["none", "high_precordial", "low_precordial", "la_ra_swap"],
            p=[.90, .04, .04, .02])))


def randomise_artifact(rng: np.random.Generator,
                       severity: float = 1.0) -> ArtifactSpec:
    """Draw an ArtifactSpec. ``severity`` scales the whole picture: ~0.3 is a
    quiet clinic 12-lead, 1.0 a typical ward monitor, >1.5 a moving
    ambulance."""
    m = float(np.clip(rng.beta(1.6, 4.0) * severity, 0, 1))
    loose = ()
    if rng.random() < 0.08 * severity:
        loose = (str(rng.choice(["RA", "LA", "LL", "V1", "V3", "V5"])),)
    return ArtifactSpec(
        motion=m,
        baseline_wander_mv=float(rng.uniform(0.02, 0.35) * severity),
        respiration_rate=float(rng.uniform(9, 26)),
        emg_uv=float(rng.uniform(4, 55) * severity),
        powerline_uv=float(rng.uniform(0, 30) * severity),
        powerline_hz=float(rng.choice([50.0, 60.0])),
        white_uv=float(rng.uniform(3, 16)),
        electrode_pop_per_min=float(rng.uniform(0, 4) * severity),
        loose_leads=loose,
        transport_vibration=float(m * rng.uniform(0, 1.0)),
        tremor_hz=float(rng.uniform(4, 8)) if rng.random() < 0.05 else None,
    )


def generate_dataset(n: int, out_dir: str | Path, *,
                     scenarios: Optional[Sequence[str]] = None,
                     weights: Optional[Sequence[float]] = None,
                     duration: float = 10.0, fs: float = 500.0,
                     artifact_severity: float = 1.0,
                     fmt: str = "npz", seed: int = 0) -> Path:
    """Generate `n` labelled recordings and an index CSV.

    fmt: 'npz' | 'csv' | 'wfdb'
    """
    out = Path(out_dir)
    (out / "signals").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    names = list(scenarios or SCENARIOS)
    p = None
    if weights is not None:
        p = np.asarray(weights, dtype=float)
        p = p / p.sum()

    rows = []
    for i in range(n):
        name = str(rng.choice(names, p=p))
        pat = randomise_patient(rng)
        art = randomise_artifact(rng, artifact_severity)
        ecg = scenario(name, patient=pat, artifact=art, duration=duration,
                       fs=fs, seed=int(rng.integers(1 << 31)))
        rid = f"{i:06d}_{name}"
        if fmt == "npz":
            ecg.save_npz(out / "signals" / f"{rid}.npz")
        elif fmt == "csv":
            to_csv(ecg, out / "signals" / f"{rid}.csv")
        elif fmt == "wfdb":
            to_wfdb(ecg, rid, out / "signals")
        else:
            raise ValueError(fmt)
        write_annotations(ecg, out / "annotations" / f"{rid}.json")
        m = ecg.measurements()
        rows.append({"id": rid, "scenario": name, "age": pat.age_years,
                     "sex": pat.sex, "motion": art.motion, **m})

    index = out / "index.csv"
    with index.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return index
