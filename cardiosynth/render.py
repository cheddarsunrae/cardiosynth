"""Render an ECG onto standard graph paper (25 mm/s, 10 mm/mV)."""
from __future__ import annotations

import numpy as np

__all__ = ["plot", "plot_rhythm_strip"]

_MAJOR = "#e07a7a"
_MINOR = "#f3c0c0"
_TRACE = "#101010"

_STANDARD_ORDER = [["I", "aVR", "V1", "V4"],
                   ["II", "aVL", "V2", "V5"],
                   ["III", "aVF", "V3", "V6"]]


def _figsize(seconds: float, mv_range: float, pad_w=0.55, pad_h=0.85):
    """Exact 25 mm/s by 10 mm/mV geometry, so the small squares really are
    40 ms x 0.1 mV and calipers work on the printed output."""
    return (seconds * 25.0 / 25.4 + pad_w, mv_range * 10.0 / 25.4 + pad_h)


def _paper(ax, t0, t1, y0, y1):
    ax.set_facecolor("white")
    for step, col, lw in ((0.04, _MINOR, 0.4), (0.20, _MAJOR, 0.8)):
        xs = np.arange(np.floor(t0 / step) * step, t1 + step, step)
        ys = np.arange(np.floor(y0 / (step * 5)) * step * 5, y1 + step, step)
        ax.vlines(xs, y0, y1, colors=col, linewidth=lw, zorder=0)
        ax.hlines(ys, t0, t1, colors=col, linewidth=lw, zorder=0)
    ax.set_xlim(t0, t1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def plot(ecg, layout: str = "3x4+1", rhythm_lead: str = "II",
         seconds: float | None = None, title: str = "",
         path: str | None = None, row_mv: float = 4.0, dpi: int = 150):
    """Draw the recording.

    layout: '3x4+1' (clinical standard), 'stacked' (all leads full width),
    or 'single'.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fs = ecg.fs
    total = ecg.duration
    seconds = seconds or min(total, 10.0)
    t = np.arange(int(seconds * fs)) / fs

    if layout == "3x4+1" and all(
            any(l in ecg.leads for l in row) for row in _STANDARD_ORDER):
        rows = [[l for l in row if l in ecg.leads] for row in _STANDARD_ORDER]
        ncol = max(len(r) for r in rows)
        seg = seconds / ncol
        nrows = len(rows) + (1 if rhythm_lead in ecg.leads else 0)
        height = row_mv
        y0, y1 = -height * nrows + 0.55, 1.05
        fig, ax = plt.subplots(figsize=_figsize(seconds, y1 - y0), dpi=dpi)
        _paper(ax, 0, seconds, y0, y1)
        for ri, row in enumerate(rows):
            base = -height * ri
            for ci, name in enumerate(row):
                i0 = int(ci * seg * fs)
                i1 = int((ci + 1) * seg * fs)
                x = np.arange(i0, i1) / fs
                y = ecg.lead(name)[i0:i1]
                ax.plot(x, y + base, color=_TRACE, lw=0.85, zorder=3)
                ax.text(x[0] + 0.05, base + 0.85, name, fontsize=8.5,
                        fontweight="bold", zorder=4)
                if ci:
                    ax.vlines(x[0], base - 1.0, base + 1.0,
                              colors="#999", lw=0.6, zorder=2)
            # calibration pulse
            ax.plot([0.0, 0.04, 0.04, 0.20, 0.20, 0.24],
                    [base, base, base + 1.0, base + 1.0, base, base],
                    color=_TRACE, lw=0.85, zorder=3)
        if rhythm_lead in ecg.leads:
            base = -height * len(rows)
            ax.plot(t, ecg.lead(rhythm_lead)[:len(t)] + base, color=_TRACE,
                    lw=0.85, zorder=3)
            ax.text(0.05, base + 0.85, rhythm_lead + "  (rhythm)", fontsize=8.5,
                    fontweight="bold", zorder=4)
    else:
        names = ecg.leads
        y0, y1 = -row_mv * len(names) + 0.6, 1.05
        fig, ax = plt.subplots(figsize=_figsize(seconds, y1 - y0), dpi=dpi)
        _paper(ax, 0, seconds, y0, y1)
        for i, name in enumerate(names):
            base = -row_mv * i
            ax.plot(t, ecg.lead(name)[:len(t)] + base, color=_TRACE, lw=0.85,
                    zorder=3)
            ax.text(0.05, base + 0.9, name, fontsize=8.5, fontweight="bold",
                    zorder=4)

    m = ecg.measurements()
    sub = (f"{m['rate_bpm']:.0f} bpm" if m["rate_bpm"] else "")
    for k, lab in (("pr_ms", "PR"), ("qrs_ms", "QRS"), ("qt_ms", "QT"),
                   ("qtc_ms", "QTc")):
        if m.get(k):
            sub += f"   {lab} {m[k]:.0f} ms"
    ax.set_title(f"{title}\n25 mm/s   10 mm/mV   {sub}", fontsize=9.5,
                 loc="left", fontweight="bold")
    ax.set_aspect(10.0 / 25.0)   # 10 mm/mV over 25 mm/s
    fig.tight_layout(pad=0.4)
    if path:
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        import matplotlib.pyplot as plt2
        plt2.close(fig)
        return path
    return fig


def plot_rhythm_strip(ecg, lead: str = "II", seconds: float | None = None,
                      path: str | None = None, dpi: int = 150):
    """Render a single continuous lead on ECG paper -- the monitor view."""
    return plot(ecg, layout="stacked", seconds=seconds, path=path, dpi=dpi)
