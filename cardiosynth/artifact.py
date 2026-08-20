"""
Artifact model.

Noise is generated *at each electrode*, then propagated through the same lead
network the real machine uses:

    I  = LA - RA          aVR = RA - (LA+LL)/2      Vn = Vn - (RA+LA+LL)/3
    II = LL - RA          aVL = LA - (RA+LL)/2
    III= LL - LA          aVF = LL - (RA+LA)/2

That single choice buys a lot of realism for free. A loose LA electrode
corrupts I, III, aVL and aVR while leaving II pristine -- the classic
"artifact in one limb lead" pattern that tells a paramedic which electrode to
re-stick. A wandering V3 shows up only in V3 (plus a whisper of nothing in the
limb leads, since V electrodes don't feed the Wilson terminal). No lead-level
noise model reproduces that.
"""
from __future__ import annotations

import numpy as np

__all__ = ["ELECTRODES", "electrode_noise", "to_lead_noise", "apply_bandwidth",
           "quantise"]

ELECTRODES = ["RA", "LA", "LL", "RL", "V1", "V2", "V3", "V4", "V5", "V6"]

# per-electrode susceptibility to gross body motion (limb leads move most)
_MOTION_GAIN = {"RA": 1.00, "LA": 1.00, "LL": 1.15, "RL": 0.9,
                "V1": 0.45, "V2": 0.45, "V3": 0.5, "V4": 0.55,
                "V5": 0.65, "V6": 0.7}
# proximity to large skeletal muscle -> EMG pickup
_EMG_GAIN = {"RA": 1.0, "LA": 1.0, "LL": 1.2, "RL": 1.0,
             "V1": 0.5, "V2": 0.5, "V3": 0.55, "V4": 0.6,
             "V5": 0.8, "V6": 0.9}


def _bandlimited(rng, n, fs, lo, hi, rms):
    """Noise shaped in the frequency domain -- cheap and exactly controllable."""
    if rms <= 0:
        return np.zeros(n)
    spec = rng.standard_normal(n // 2 + 1) + 1j * rng.standard_normal(n // 2 + 1)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    mask = ((f >= lo) & (f <= hi)).astype(float)
    # soften the edges so it doesn't ring
    mask = np.convolve(mask, np.ones(5) / 5, mode="same")
    x = np.fft.irfft(spec * mask, n=n)
    s = np.std(x)
    return x / s * rms if s > 0 else x


def electrode_noise(spec, fs: float, n: int, rng: np.random.Generator
                    ) -> dict[str, np.ndarray]:
    """Generate the noise present at each electrode.

    Returns ``{electrode_name: ndarray}`` covering baseline wander with
    respiration, EMG, tremor, powerline hum, white noise, electrode pops,
    gross motion, transport vibration, CPR compressions, and lead-off
    saturation. Propagate it with :func:`to_lead_noise`.
    """
    t = np.arange(n) / fs
    out = {}
    resp_phase = rng.uniform(0, 2 * np.pi)
    for e in ELECTRODES:
        x = np.zeros(n)

        # respiratory baseline wander, each electrode with its own phase/depth
        if spec.baseline_wander_mv > 0:
            ph = resp_phase + rng.uniform(-0.6, 0.6)
            amp = spec.baseline_wander_mv * rng.uniform(0.6, 1.4)
            fr = spec.respiration_rate / 60.0
            x += amp * (np.sin(2 * np.pi * fr * t + ph)
                        + 0.32 * np.sin(4 * np.pi * fr * t + ph * 1.7))
            x += _bandlimited(rng, n, fs, 0.02, 0.30, amp * 0.55)

        # muscle / EMG
        g = _EMG_GAIN[e]
        if spec.emg_uv > 0:
            base = _bandlimited(rng, n, fs, 18.0, 120.0,
                                spec.emg_uv * 1e-3 * g)
            env = 1.0 + 1.8 * np.clip(_bandlimited(rng, n, fs, 0.1, 1.2, 1.0), 0, None)
            x += base * env

        if spec.tremor_hz:
            f0 = spec.tremor_hz
            amp = 0.09 * g * rng.uniform(0.7, 1.3)
            jitter = np.cumsum(rng.standard_normal(n)) / fs * 0.6
            x += amp * np.sin(2 * np.pi * f0 * t + jitter)

        # gross motion: rare large low-frequency excursions
        if spec.motion > 0:
            k = rng.poisson(spec.motion * 6.0 * (n / fs) / 10.0)
            for _ in range(int(k)):
                i0 = int(rng.integers(0, n))
                w = int(rng.uniform(0.12, 0.65) * fs)
                a = spec.motion * rng.uniform(0.25, 1.6) * _MOTION_GAIN[e]
                a *= rng.choice([-1, 1])
                seg = np.arange(min(w, n - i0))
                x[i0:i0 + len(seg)] += a * np.sin(
                    np.pi * seg / max(len(seg), 1)) ** 2
            x += _bandlimited(rng, n, fs, 0.5, 8.0,
                              spec.motion * 0.06 * _MOTION_GAIN[e])

        # ambulance / transport vibration
        if spec.transport_vibration > 0:
            x += _bandlimited(rng, n, fs, 4.0, 18.0,
                              spec.transport_vibration * 0.05 * _MOTION_GAIN[e])
            x += spec.transport_vibration * 0.03 * _MOTION_GAIN[e] * np.sin(
                2 * np.pi * rng.uniform(1.2, 2.4) * t + rng.uniform(0, 6.28))

        # loose electrode: sporadic step + decay transients
        rate = spec.electrode_pop_per_min + (
            18.0 if e in spec.loose_leads else 0.0)
        if rate > 0:
            k = rng.poisson(rate * (n / fs) / 60.0)
            for _ in range(int(k)):
                i0 = int(rng.integers(0, n))
                a = rng.uniform(0.3, 2.2) * rng.choice([-1, 1])
                tau = rng.uniform(0.06, 0.45)
                seg = np.arange(n - i0) / fs
                x[i0:] += a * np.exp(-seg / tau)

        # powerline
        if spec.powerline_uv > 0 and not spec.ac_notch_applied:
            a = spec.powerline_uv * 1e-3 * rng.uniform(0.7, 1.3)
            ph = rng.uniform(0, 2 * np.pi)
            x += a * np.sin(2 * np.pi * spec.powerline_hz * t + ph)
            x += 0.25 * a * np.sin(6 * np.pi * spec.powerline_hz * t + ph)

        if spec.white_uv > 0:
            x += rng.standard_normal(n) * spec.white_uv * 1e-3

        # CPR compressions -- a dominant EMS artifact
        if spec.cpr_rate > 0:
            f0 = spec.cpr_rate / 60.0
            ph = rng.uniform(0, 2 * np.pi)
            drift = 0.06 * np.sin(2 * np.pi * 0.05 * t)
            base = np.sin(2 * np.pi * f0 * (1 + drift) * t + ph)
            comp = np.sign(base) * np.abs(base) ** 2.2
            x += spec.cpr_depth_mv * _MOTION_GAIN[e] * (
                comp + 0.28 * np.sin(4 * np.pi * f0 * t + ph))

        if e in spec.lead_off:
            x = rng.standard_normal(n) * 0.02 + 3.0   # rail / flatline offset
        out[e] = x
    return out


def to_lead_noise(en: dict[str, np.ndarray], leads) -> dict[str, np.ndarray]:
    """Propagate electrode noise into lead noise."""
    RA, LA, LL = en["RA"], en["LA"], en["LL"]
    wct = (RA + LA + LL) / 3.0
    out = {
        "I": LA - RA,
        "II": LL - RA,
        "III": LL - LA,
        "aVR": RA - (LA + LL) / 2.0,
        "aVL": LA - (RA + LL) / 2.0,
        "aVF": LL - (RA + LA) / 2.0,
    }
    for k, v in en.items():
        if k.startswith("V"):
            out[k] = v - wct
    return {k: out[k] for k in leads if k in out}


# --------------------------------------------------------------------------
# acquisition filters
# --------------------------------------------------------------------------

_BANDS = {
    "diagnostic": (0.05, 150.0),
    "st_monitor": (0.05, 40.0),
    "monitor":    (0.50, 40.0),
    "ambulatory": (0.67, 25.0),
    "none":       None,
}


def apply_bandwidth(x: np.ndarray, fs: float, mode: str) -> np.ndarray:
    """Emulate the recorder's frequency response.

    Worth taking seriously: 'monitor' mode's 0.5 Hz high-pass is exactly what
    distorts ST segments and is why ST measurement off a monitor strip is
    unreliable. Modelling it lets you generate matched diagnostic/monitor
    pairs of the same underlying event.
    """
    band = _BANDS.get(mode)
    if band is None:
        return x
    from scipy.signal import butter, sosfiltfilt
    lo, hi = band
    hi = min(hi, fs / 2.0 * 0.95)
    out = x
    if lo > 0:
        sos = butter(2, lo / (fs / 2), btype="highpass", output="sos")
        out = sosfiltfilt(sos, out, axis=-1)
    sos = butter(4, hi / (fs / 2), btype="lowpass", output="sos")
    return sosfiltfilt(sos, out, axis=-1)


def quantise(x: np.ndarray, bits: int, full_scale_mv: float) -> np.ndarray:
    """Apply ADC quantisation -- visible stair-stepping at low bit depths."""
    lsb = 2.0 * full_scale_mv / (2 ** bits)
    return np.round(x / lsb) * lsb
