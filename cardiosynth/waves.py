"""Elementary time-domain basis functions used to build dipole trajectories."""
from __future__ import annotations

import numpy as np

__all__ = ["gauss", "skew_gauss", "notched", "smoothstep", "half_cosine",
           "ramp_plateau"]


def gauss(t: np.ndarray, centre: float, sigma: float) -> np.ndarray:
    """Unit-height Gaussian -- the primitive every wave is built from."""
    if sigma <= 0:
        return np.zeros_like(t)
    z = (t - centre) / sigma
    out = np.zeros_like(t)
    m = np.abs(z) < 6.0          # truncate: cheap and removes numeric tails
    out[m] = np.exp(-0.5 * z[m] ** 2)
    return out


def skew_gauss(t: np.ndarray, centre: float, sigma: float,
               skew: float = 0.0) -> np.ndarray:
    """Gaussian whose width varies smoothly across the peak.

    skew > 0 -> slower downstroke (fat right tail), the normal T-wave shape is
    skew < 0 (slow rise, brisk fall) in the *ascending limb* sense used here.
    """
    if sigma <= 0:
        return np.zeros_like(t)
    s = sigma * (1.0 + skew * np.tanh((t - centre) / (2.0 * sigma)))
    s = np.maximum(s, sigma * 0.25)
    z = (t - centre) / s
    out = np.zeros_like(t)
    m = np.abs(z) < 6.0
    out[m] = np.exp(-0.5 * z[m] ** 2)
    return out


def notched(t: np.ndarray, centre: float, sigma: float,
            split: float, ratio: float = 1.0) -> np.ndarray:
    """Two overlapping gaussians -- notched/bifid waves (P mitrale, rSR')."""
    return gauss(t, centre - split / 2, sigma) + ratio * gauss(
        t, centre + split / 2, sigma)


def smoothstep(t: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """C1-continuous 0->1 ramp between t0 and t1."""
    if t1 <= t0:
        return (t >= t1).astype(float)
    x = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def half_cosine(t: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """Raised-cosine window, 0 outside [t0, t1], 1 at the midpoint."""
    if t1 <= t0:
        return np.zeros_like(t)
    x = (t - t0) / (t1 - t0)
    out = np.zeros_like(t)
    m = (x >= 0) & (x <= 1)
    out[m] = 0.5 * (1.0 - np.cos(2 * np.pi * x[m]))
    return out


def ramp_plateau(t: np.ndarray, t_on: float, t_rise: float,
                 t_hold: float, t_fall: float) -> np.ndarray:
    """Rise, hold, decay -- the shape of an injury-current ST plateau."""
    up = smoothstep(t, t_on, t_on + t_rise)
    down = 1.0 - smoothstep(t, t_on + t_rise + t_hold,
                            t_on + t_rise + t_hold + t_fall)
    return np.clip(np.minimum(up, down), 0.0, 1.0)
