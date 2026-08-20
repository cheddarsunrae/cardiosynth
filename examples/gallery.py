"""Render a gallery of scenarios plus a few composed pathologies."""
from pathlib import Path

import cardiosynth as cs

OUT = Path("gallery")
OUT.mkdir(exist_ok=True)

art = cs.ArtifactSpec(baseline_wander_mv=0.04, emg_uv=9, powerline_uv=5,
                      white_uv=5)

for name in cs.SCENARIOS:
    ecg = cs.scenario(name, seed=11, artifact=art, duration=10)
    cs.plot(ecg, title=name.replace("_", " ").title(),
            path=str(OUT / f"{name}.png"))

# ---- combinations that were never enumerated anywhere in the library -------

combos = {
    "rbbb_lafb_inferior_stemi_hyperk": dict(
        rhythm="sinus", rate=58, age=74, sex="male",
        defect=cs.ConductionDefect(bundle_branch="rbbb", fascicular="lafb"),
        electrolytes=cs.Electrolytes(potassium_mmol=6.3),
        lesions=[cs.STTLesion(kind="st_elevation", territory="inferior",
                              culprit_artery="rca", magnitude_mv=0.30,
                              shape="convex")]),
    "lvh_strain_with_lateral_ischaemia": dict(
        rhythm="sinus", rate=96,
        hypertrophy=cs.Hypertrophy(lvh=0.9, lae=0.7, strain=True),
        lesions=[cs.STTLesion(kind="st_depression", territory="subendocardial",
                              magnitude_mv=0.18, shape="downsloping")]),
    "afib_with_pvcs_in_ambulance": dict(
        rhythm="fib", atrial_rate=500,
        av=cs.AVNodeModel(erp_ms=260, ah_gain_ms=70, tau_ms=120),
        ectopy=cs.EctopyModel(pvc_per_min=14, multifocal=True,
                              pvc_sites=("rv_apex", "lv_lateral")),
        artifact=cs.ArtifactSpec(motion=0.55, transport_vibration=0.7,
                                 emg_uv=35, baseline_wander_mv=0.25,
                                 electrode_pop_per_min=2)),
    "paediatric_wpw": dict(
        rhythm="sinus", rate=110, age=7,
        preexcitation=cs.Preexcitation(present=True, pathway="right_lateral",
                                       delta_fraction=0.7)),
    "posterior_mi_right_sided_leads": dict(
        rhythm="sinus", rate=62,
        leads=["I", "II", "III", "aVR", "aVL", "aVF",
               "V1", "V4R", "V5", "V6", "V7", "V8", "V9"],
        lesions=[cs.STTLesion(kind="st_elevation", territory="inferior",
                              culprit_artery="rca", magnitude_mv=0.28),
                 cs.STTLesion(kind="st_elevation", territory="posterior",
                              magnitude_mv=0.22),
                 cs.STTLesion(kind="st_elevation",
                              territory="right_ventricle",
                              magnitude_mv=0.16)]),
}

for name, kw in combos.items():
    ecg = cs.simulate(seed=5, duration=10, **kw)
    layout = "3x4+1" if len(ecg.leads) == 12 else "stacked"
    cs.plot(ecg, layout=layout, title=name.replace("_", " "),
            path=str(OUT / f"{name}.png"))
    print(name, ecg.measurements())

print(f"wrote {len(list(OUT.glob('*.png')))} figures to {OUT}/")
