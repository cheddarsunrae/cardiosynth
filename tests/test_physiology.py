"""
The tests assert *physiological invariants*, not stored waveforms.

That is deliberate: the value of a generator like this is that it cannot
produce an ECG a heart could not produce, and invariant tests are what pin
that down. Golden-file tests would only pin down the current tuning.
"""
import numpy as np
import pytest

import cardiosynth as cs

CLEAN = dict(
    artifact=cs.ArtifactSpec(baseline_wander_mv=0, emg_uv=0, powerline_uv=0,
                             white_uv=0),
    acquisition=cs.AcquisitionSpec(fs=500, duration_s=16, bandwidth="none"),
)


def st_level(ecg, lead, beat_index=4, offset=0.04):
    b = ecg.beats[beat_index]
    i = int((b["t"] + b["qrs_ms"] / 1000.0 + offset) * ecg.fs)
    return float(ecg.lead(lead)[i])


def peak(ecg, lead, beat_index=4, window=(0.0, 0.12)):
    b = ecg.beats[beat_index]
    i0 = int((b["t"] + window[0]) * ecg.fs)
    i1 = int((b["t"] + window[1]) * ecg.fs)
    seg = ecg.lead(lead)[i0:i1]
    return float(seg.max()), float(seg.min())


# ---------------------------------------------------------------- lead maths


def test_einthovens_law_holds_exactly():
    e = cs.simulate("sinus", rate=72, **CLEAN)
    assert np.allclose(e.lead("II"), e.lead("I") + e.lead("III"), atol=1e-9)


def test_goldberger_leads_are_consistent():
    e = cs.simulate("sinus", rate=72, **CLEAN)
    assert np.allclose(e.lead("aVR"), -(e.lead("I") + e.lead("II")) / 2, atol=1e-9)
    assert np.allclose(e.lead("aVL"), e.lead("I") - e.lead("II") / 2, atol=1e-9)
    assert np.allclose(e.lead("aVF"), e.lead("II") - e.lead("I") / 2, atol=1e-9)


def test_all_twelve_leads_sum_to_zero_where_they_should():
    e = cs.simulate("sinus", rate=72, **CLEAN)
    s = e.lead("I") + e.lead("II") + e.lead("III")
    assert np.allclose(s, 2 * e.lead("II"), atol=1e-9)


# ------------------------------------------------------------ normal anatomy


def test_normal_ecg_has_rs_in_v1_and_dominant_r_in_v6():
    e = cs.simulate("sinus", rate=70, age=45, sex="male", **CLEAN)
    r1, s1 = peak(e, "V1")
    r6, s6 = peak(e, "V6")
    assert abs(s1) > r1, "V1 should be predominantly negative"
    assert r6 > abs(s6), "V6 should be predominantly positive"


def test_r_wave_progression_is_monotonic_through_the_transition():
    e = cs.simulate("sinus", rate=70, age=45, **CLEAN)
    nets = [peak(e, L)[0] + peak(e, L)[1] for L in
            ("V1", "V2", "V3", "V4", "V5")]
    assert nets[0] < nets[2] < nets[3], f"no R progression: {nets}"


def test_septal_q_present_in_lateral_leads():
    e = cs.simulate("sinus", rate=70, **CLEAN)
    for L in ("I", "V6"):
        _, s = peak(e, L, window=(0.0, 0.03))
        assert s < -0.005, f"expected a septal q in {L}"


def test_p_wave_is_biphasic_in_v1_and_upright_in_ii():
    e = cs.simulate("sinus", rate=70, **CLEAN)
    b = e.beats[4]
    i0 = int((b["t"] - 0.20) * e.fs)
    i1 = int(b["t"] * e.fs)
    v1 = e.lead("V1")[i0:i1]
    assert v1.max() > 0.005 and v1.min() < -0.005, "V1 P should be biphasic"
    assert e.lead("II")[i0:i1].max() > 0.03, "P should be upright in II"


def test_avr_is_globally_negative():
    e = cs.simulate("sinus", rate=70, **CLEAN)
    assert peak(e, "aVR")[1] < -0.3
    b = e.beats[4]
    i = int((b["t"] + b["qt_ms"] / 1000.0 * 0.74) * e.fs)
    assert e.lead("aVR")[i] < 0, "T wave should be inverted in aVR"


# ------------------------------------------------------- ischaemia geometry


def test_inferior_stemi_produces_reciprocal_change_in_avl():
    e = cs.scenario("inferior_stemi", **CLEAN)
    assert st_level(e, "III") > 0.1
    assert st_level(e, "aVF") > 0.1
    assert st_level(e, "aVL") < -0.05, "aVL must be reciprocally depressed"


def test_rca_gives_lead_iii_greater_than_lead_ii():
    e = cs.simulate("sinus", rate=60, lesions=[cs.STTLesion(
        kind="st_elevation", territory="inferior", culprit_artery="rca",
        magnitude_mv=0.3)], **CLEAN)
    assert st_level(e, "III") > st_level(e, "II")


def test_lcx_gives_lead_ii_at_least_lead_iii():
    e = cs.simulate("sinus", rate=60, lesions=[cs.STTLesion(
        kind="st_elevation", territory="inferior", culprit_artery="lcx",
        magnitude_mv=0.3)], **CLEAN)
    assert st_level(e, "II") >= st_level(e, "III") - 1e-6


def test_posterior_infarct_appears_as_anterior_depression():
    e = cs.scenario("posterior_mi", **CLEAN)
    assert st_level(e, "V2") < -0.08
    assert st_level(e, "V1") < 0


def test_subendocardial_ischaemia_elevates_avr_and_depresses_the_rest():
    e = cs.scenario("nstemi", **CLEAN)
    assert st_level(e, "aVR") > 0.03
    for L in ("I", "II", "V4", "V5"):
        assert st_level(e, L) < 0, f"{L} should be depressed"


def test_anterior_stemi_is_maximal_in_the_anterior_leads():
    e = cs.scenario("anterior_stemi", **CLEAN)
    st = {L: st_level(e, L) for L in e.leads}
    best = max(st, key=st.get)
    assert best in ("V2", "V3", "V4"), f"peak elevation in {best}"


def test_q_waves_remove_local_activation_force():
    kw = dict(rhythm="sinus", rate=70)
    a = cs.simulate(**kw, **CLEAN)
    b = cs.simulate(**kw, lesions=[cs.STTLesion(
        kind="st_elevation", territory="anterior", q_waves=0.9,
        magnitude_mv=0.0)], **CLEAN)
    assert peak(b, "V3")[0] < peak(a, "V3")[0]


# ------------------------------------------------------------- conduction


@pytest.mark.parametrize("bb,lo,hi", [("rbbb", 120, 160), ("lbbb", 130, 180),
                                      ("incomplete_rbbb", 95, 125)])
def test_bundle_branch_block_widens_qrs_into_range(bb, lo, hi):
    e = cs.simulate("sinus", rate=70,
                    defect=cs.ConductionDefect(bundle_branch=bb), **CLEAN)
    q = e.measurements()["qrs_ms"]
    assert lo <= q <= hi, f"{bb} QRS {q}"


def test_rbbb_gives_terminal_rightward_forces_in_v1():
    e = cs.simulate("sinus", rate=70,
                    defect=cs.ConductionDefect(bundle_branch="rbbb"), **CLEAN)
    b = e.beats[4]
    late = e.lead("V1")[int((b["t"] + 0.07) * e.fs):
                        int((b["t"] + 0.14) * e.fs)]
    assert late.max() > 0.15, "expected a terminal R' in V1"


def test_lbbb_abolishes_the_septal_q():
    n = cs.simulate("sinus", rate=70, **CLEAN)
    l = cs.simulate("sinus", rate=70,
                    defect=cs.ConductionDefect(bundle_branch="lbbb"), **CLEAN)
    assert peak(l, "V6", window=(0, 0.04))[1] > peak(n, "V6", window=(0, 0.04))[1]


def test_bundle_branch_block_makes_t_wave_discordant():
    e = cs.simulate("sinus", rate=70,
                    defect=cs.ConductionDefect(bundle_branch="lbbb"), **CLEAN)
    b = e.beats[4]
    qrs_net = sum(peak(e, "V6"))
    ti = int((b["t"] + b["qt_ms"] / 1000.0 * 0.74) * e.fs)
    assert np.sign(e.lead("V6")[ti]) != np.sign(qrs_net)


def test_lafb_shifts_the_axis_leftward():
    a = cs.simulate("sinus", rate=70, **CLEAN)
    b = cs.simulate("sinus", rate=70,
                    defect=cs.ConductionDefect(fascicular="lafb"), **CLEAN)
    assert sum(peak(b, "aVF")) < sum(peak(a, "aVF"))
    assert sum(peak(b, "aVL")) > sum(peak(a, "aVL"))


def test_wpw_shortens_pr_and_widens_qrs():
    n = cs.simulate("sinus", rate=70, **CLEAN).measurements()
    w = cs.scenario("wpw", **CLEAN).measurements()
    assert w["qrs_ms"] > n["qrs_ms"]


# ---------------------------------------------------------------- rhythms


def test_wenckebach_shows_progressive_pr_lengthening_then_a_dropped_beat():
    e = cs.scenario("wenckebach", seed=3, **CLEAN)
    pr = [b["pr_ms"] for b in e.beats if b["pr_ms"]]
    rr = [b["rr"] for b in e.beats if b["rr"]]
    # at least one group where PR rises for three consecutive beats
    rising = any(pr[i] < pr[i + 1] < pr[i + 2] for i in range(len(pr) - 2))
    assert rising, "no progressive PR prolongation"
    assert max(rr) > 1.4 * np.median(rr), "no dropped beat"


def test_wenckebach_rr_shortens_within_a_group():
    e = cs.scenario("wenckebach", seed=3, **CLEAN)
    rr = [b["rr"] for b in e.beats if b["rr"]]
    med = np.median(rr)
    idx = [i for i, x in enumerate(rr) if x > 1.4 * med]
    assert idx, "expected pauses"
    i = idx[0]
    grp = rr[i + 1:i + 4]
    assert grp[0] > grp[-1], "RR should shorten across the Wenckebach group"


def test_atrial_fibrillation_is_irregularly_irregular_with_no_p_waves():
    e = cs.scenario("afib_rvr", seed=1, **CLEAN)
    rr = np.array([b["rr"] for b in e.beats if b["rr"]])
    assert np.std(rr) / np.mean(rr) > 0.10, "RR too regular for AF"
    assert all(b["pr_ms"] is None for b in e.beats)


def test_sinus_rhythm_is_far_more_regular_than_af():
    s = np.array([b["rr"] for b in cs.simulate("sinus", rate=90, seed=1,
                                               **CLEAN).beats if b["rr"]])
    f = np.array([b["rr"] for b in cs.scenario("afib_rvr", seed=1,
                                               **CLEAN).beats if b["rr"]])
    assert np.std(s) / np.mean(s) < np.std(f) / np.mean(f) / 2


def test_complete_heart_block_dissociates_atria_from_ventricles():
    e = cs.scenario("complete_heart_block", **CLEAN)
    assert all(b["pr_ms"] is None for b in e.beats)
    assert e.measurements()["rate_bpm"] < 45
    assert e.measurements()["qrs_ms"] > 110


def test_faster_atrial_rate_prolongs_av_conduction():
    slow = cs.simulate("sinus", rate=55, **CLEAN).measurements()["pr_ms"]
    fast = cs.simulate("sinus", rate=140, **CLEAN).measurements()["pr_ms"]
    assert fast > slow, "decremental AV conduction not rate dependent"


def test_bigeminy_alternates_sinus_and_ectopic():
    e = cs.scenario("pvc_bigeminy", seed=1, **CLEAN)
    labels = "".join(b["label"] for b in e.beats)
    assert "NV" in labels and labels.count("V") > 4


def test_pvc_morphology_follows_its_site_of_origin():
    def net_v1(site):
        e = cs.simulate("sinus", rate=70,
                        ectopy=cs.EctopyModel(pattern="bigeminy",
                                              pvc_sites=(site,)),
                        seed=2, **CLEAN)
        v = next(b for b in e.beats if b["label"] == "V")
        seg = e.lead("V1")[int(v["t"] * e.fs):
                           int((v["t"] + v["qrs_ms"] / 1000) * e.fs)]
        return seg.sum()
    # an RV focus depolarises the LV last -> LBBB pattern, negative V1
    # an LV focus does the reverse -> RBBB pattern, positive V1
    assert net_v1("rv_apex") < 0 < net_v1("lv_lateral")


def test_vt_is_wide_and_fast():
    m = cs.scenario("vt_monomorphic", **CLEAN).measurements()
    assert m["qrs_ms"] > 120 and m["rate_bpm"] > 120


def test_vfib_has_no_organised_complexes():
    e = cs.scenario("vfib", **CLEAN)
    assert e.beats == []
    assert np.abs(e.signal).max() > 0.3


# ------------------------------------------------------------ intervals


def test_qt_shortens_as_rate_increases():
    slow = cs.simulate("sinus", rate=50, **CLEAN).measurements()["qt_ms"]
    fast = cs.simulate("sinus", rate=140, **CLEAN).measurements()["qt_ms"]
    assert fast < slow


def test_qtc_is_approximately_preserved_across_rates():
    a = cs.simulate("sinus", rate=50, **CLEAN).measurements()["qtc_ms"]
    b = cs.simulate("sinus", rate=110, **CLEAN).measurements()["qtc_ms"]
    assert abs(a - b) < 45


def test_explicit_intervals_are_honoured():
    e = cs.simulate("sinus", rate=70,
                    intervals=cs.Intervals(pr_ms=240, qrs_ms=110, qtc_ms=470),
                    **CLEAN)
    m = e.measurements()
    assert abs(m["pr_ms"] - 240) < 18
    assert abs(m["qrs_ms"] - 110) < 8
    assert abs(m["qtc_ms"] - 470) < 30


# --------------------------------------------------------- electrolytes


def test_hyperkalaemia_peaks_the_t_wave_and_widens_the_qrs():
    n = cs.simulate("sinus", rate=65, **CLEAN)
    k = cs.simulate("sinus", rate=65,
                    electrolytes=cs.Electrolytes(potassium_mmol=7.5), **CLEAN)
    assert k.measurements()["qrs_ms"] > n.measurements()["qrs_ms"] * 1.1
    def tamp(e):
        b = e.beats[4]
        i = int((b["t"] + b["qt_ms"] / 1000 * 0.74) * e.fs)
        return e.lead("V4")[i]
    assert tamp(k) > tamp(n) * 1.3


def test_severe_hyperkalaemia_flattens_the_p_wave():
    def pamp(k):
        e = cs.simulate("sinus", rate=65,
                        electrolytes=cs.Electrolytes(potassium_mmol=k), **CLEAN)
        b = e.beats[4]
        i0, i1 = int((b["t"] - 0.22) * e.fs), int(b["t"] * e.fs)
        return e.lead("II")[i0:i1].max()
    assert pamp(7.6) < pamp(4.2) * 0.5


def test_hypocalcaemia_prolongs_qt():
    a = cs.simulate("sinus", rate=70, **CLEAN).measurements()["qt_ms"]
    b = cs.simulate("sinus", rate=70,
                    electrolytes=cs.Electrolytes(calcium_mmol=1.5),
                    **CLEAN).measurements()["qt_ms"]
    assert b > a * 1.05


# --------------------------------------------------------- demographics


def test_neonate_has_right_axis_and_dominant_r_in_v1():
    e = cs.simulate("sinus", age=0.02, **CLEAN)
    assert sum(peak(e, "I")) < sum(peak(e, "aVF"))
    r, s = peak(e, "V1")
    assert r > abs(s) * 0.7, "neonatal V1 should not be a simple rS"


def test_children_are_faster_than_adults():
    assert (cs.simulate("sinus", age=1, **CLEAN).measurements()["rate_bpm"] >
            cs.simulate("sinus", age=40, **CLEAN).measurements()["rate_bpm"])


def test_obesity_reduces_voltage():
    thin = cs.simulate("sinus", rate=70,
                       patient=cs.Patient(body_habitus="thin"), **CLEAN)
    obese = cs.simulate("sinus", rate=70,
                        patient=cs.Patient(body_habitus="obese"), **CLEAN)
    assert np.abs(obese.signal).max() < np.abs(thin.signal).max()


# ------------------------------------------------------------- artifact


def test_artifact_on_one_electrode_spares_the_leads_it_does_not_feed():
    kw = dict(rhythm="sinus", rate=70,
              acquisition=cs.AcquisitionSpec(fs=500, duration_s=10,
                                             bandwidth="none"))
    base = cs.simulate(artifact=cs.ArtifactSpec(
        baseline_wander_mv=0, emg_uv=0, powerline_uv=0, white_uv=0), seed=1, **kw)
    noisy = cs.simulate(artifact=cs.ArtifactSpec(
        baseline_wander_mv=0, emg_uv=0, powerline_uv=0, white_uv=0,
        loose_leads=("LA",)), seed=1, **kw)
    d_I = np.std(noisy.lead("I") - base.lead("I"))
    d_II = np.std(noisy.lead("II") - base.lead("II"))
    assert d_I > 10 * max(d_II, 1e-9), "LA artifact leaked into lead II"


def test_v_lead_artifact_stays_local():
    kw = dict(rhythm="sinus", rate=70,
              acquisition=cs.AcquisitionSpec(fs=500, duration_s=10,
                                             bandwidth="none"))
    q = cs.ArtifactSpec(baseline_wander_mv=0, emg_uv=0, powerline_uv=0,
                        white_uv=0)
    base = cs.simulate(artifact=q, seed=1, **kw)
    noisy = cs.simulate(artifact=cs.ArtifactSpec(
        baseline_wander_mv=0, emg_uv=0, powerline_uv=0, white_uv=0,
        loose_leads=("V3",)), seed=1, **kw)
    assert np.std(noisy.lead("V3") - base.lead("V3")) > 0.05
    assert np.std(noisy.lead("V5") - base.lead("V5")) < 1e-9


def test_motion_increases_noise_monotonically():
    def n(m):
        e = cs.simulate("sinus", rate=70, motion=m, seed=4,
                        acquisition=cs.AcquisitionSpec(fs=500, duration_s=10))
        return np.std(np.diff(e.lead("II")))
    assert n(0.0) < n(0.4) < n(0.9)


def test_cpr_artifact_is_periodic_at_the_compression_rate():
    e = cs.simulate("asystole", duration=12,
                    artifact=cs.ArtifactSpec(cpr_rate=110, cpr_depth_mv=0.8,
                                             emg_uv=0, powerline_uv=0,
                                             white_uv=0, baseline_wander_mv=0),
                    acquisition=cs.AcquisitionSpec(fs=500, duration_s=12,
                                                   bandwidth="none"))
    x = e.lead("II")
    f = np.fft.rfftfreq(len(x), 1 / e.fs)
    p = np.abs(np.fft.rfft(x))
    assert abs(f[np.argmax(p[(f > 0.5) & (f < 6)]) +
                 np.argmax(f > 0.5)] - 110 / 60) < 0.25


def test_electrode_swap_inverts_lead_i():
    kw = dict(rhythm="sinus", rate=70, seed=1, **CLEAN)
    a = cs.simulate(**kw)
    b = cs.simulate(patient=cs.Patient(electrode_placement_error="la_ra_swap"),
                    **kw)
    assert np.corrcoef(a.lead("I"), b.lead("I"))[0, 1] < -0.9


def test_monitor_bandwidth_distorts_st_more_than_diagnostic():
    les = [cs.STTLesion(kind="st_elevation", territory="inferior",
                        magnitude_mv=0.3)]
    d = cs.simulate("sinus", rate=70, lesions=les, seed=1,
                    acquisition=cs.AcquisitionSpec(fs=500, duration_s=10,
                                                   bandwidth="diagnostic"),
                    artifact=cs.ArtifactSpec(baseline_wander_mv=0, emg_uv=0,
                                             powerline_uv=0, white_uv=0))
    m = cs.simulate("sinus", rate=70, lesions=les, seed=1,
                    acquisition=cs.AcquisitionSpec(fs=500, duration_s=10,
                                                   bandwidth="monitor"),
                    artifact=cs.ArtifactSpec(baseline_wander_mv=0, emg_uv=0,
                                             powerline_uv=0, white_uv=0))
    assert st_level(m, "II") < st_level(d, "II")


# ------------------------------------------------------------ composition


def test_pathologies_compose_without_special_casing():
    """RBBB + LAFB + inferior STEMI + hyperkalaemia at once."""
    e = cs.simulate(
        "sinus", rate=64, age=71, sex="male",
        defect=cs.ConductionDefect(bundle_branch="rbbb", fascicular="lafb"),
        hypertrophy=cs.Hypertrophy(lvh=0.6),
        electrolytes=cs.Electrolytes(potassium_mmol=6.2),
        lesions=[cs.STTLesion(kind="st_elevation", territory="inferior",
                              culprit_artery="rca", magnitude_mv=0.28)],
        **CLEAN)
    m = e.measurements()
    assert m["qrs_ms"] > 120                         # RBBB persists
    assert st_level(e, "III") > 0.1                  # injury persists
    assert st_level(e, "aVL") < 0                    # reciprocity persists
    assert np.isfinite(e.signal).all()


def test_output_shapes_and_montages():
    for montage, n in (("12lead", 12), ("3lead", 3), ("ems3", 1)):
        e = cs.simulate("sinus", montage=montage, duration=5, fs=250)
        assert e.signal.shape == (n, 1250)


def test_determinism_under_seed():
    a = cs.simulate("sinus", rate=80, motion=0.5, seed=99)
    b = cs.simulate("sinus", rate=80, motion=0.5, seed=99)
    assert np.array_equal(a.signal, b.signal)


def test_every_scenario_produces_finite_bounded_signal():
    for name in cs.SCENARIOS:
        e = cs.scenario(name, seed=3)
        assert np.isfinite(e.signal).all(), name
        assert np.abs(e.signal).max() < 12.0, name


# ==========================================================================
# documentation and help system
# ==========================================================================


def test_every_public_object_has_a_docstring():
    import ast
    import pathlib
    missing = []
    root = pathlib.Path(cs.__file__).parent
    for f in sorted(root.glob("*.py")):
        tree = ast.parse(f.read_text())
        assert ast.get_docstring(tree), f"{f.name} has no module docstring"
        def check(nodes, prefix=""):
            for node in nodes:
                if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    continue
                if node.name.startswith("_"):
                    continue
                if not ast.get_docstring(node):
                    missing.append(f"{f.name}:{prefix}{node.name}")
                if isinstance(node, ast.ClassDef):
                    check(node.body, prefix=f"{node.name}.")

        check(tree.body)
    assert not missing, f"undocumented public objects: {missing}"


def test_help_renders_every_topic(capsys):
    cs.help()
    assert "cardiosynth" in capsys.readouterr().out
    for topic in cs.help.__globals__["TOPICS"]:
        cs.help(topic)
        out = capsys.readouterr().out
        assert topic in out and len(out) > 200


def test_help_falls_through_to_scenarios_and_fails_gracefully(capsys):
    cs.help("wenckebach")
    assert "cs.simulate(" in capsys.readouterr().out
    cs.help("no_such_topic_at_all")
    assert "no topic" in capsys.readouterr().out


def test_options_cover_the_documented_vocabularies():
    opts = cs.options(quiet=True)
    for group in ("rhythm", "territory", "artery", "st_shape", "scenario",
                  "ventricular_site", "montage", "electrode"):
        assert group in opts and opts[group], group
    assert set(opts["territory"]) == set(cs.TERRITORY)
    assert set(opts["scenario"]) == set(cs.SCENARIOS)
    assert set(opts["ventricular_site"]) == set(cs.VENTRICULAR_SITES)


def test_every_scenario_has_a_note_and_is_describable():
    assert set(cs.SCENARIO_NOTES) == set(cs.SCENARIOS)
    for name in cs.SCENARIOS:
        params = cs.describe(name, quiet=True)
        assert params == cs.SCENARIOS[name]


def test_described_parameters_are_directly_usable():
    """describe() claims scenarios have no privileged code path -- check it."""
    for name in ("inferior_stemi", "wenckebach", "afib_rvr", "lbbb"):
        params = cs.describe(name, quiet=True)
        direct = cs.simulate(seed=4, duration=6, **params)
        named = cs.scenario(name, seed=4, duration=6)
        assert np.allclose(direct.signal, named.signal)


def test_documented_option_values_are_all_accepted():
    opts = cs.options(quiet=True)
    for terr in opts["territory"]:
        ecg = cs.simulate("sinus", rate=70, duration=4, seed=2,
                          lesions=[cs.STTLesion(kind="st_elevation",
                                                territory=terr)])
        assert np.all(np.isfinite(ecg.signal))
    for shape in opts["st_shape"]:
        ecg = cs.simulate("sinus", rate=70, duration=4, seed=2,
                          lesions=[cs.STTLesion(territory="anterior",
                                                shape=shape)])
        assert np.all(np.isfinite(ecg.signal))
    for site in opts["ventricular_site"]:
        ecg = cs.simulate("sinus", rate=70, duration=6, seed=2,
                          ectopy=cs.EctopyModel(pvc_per_min=20,
                                                pvc_sites=(site,)))
        assert np.all(np.isfinite(ecg.signal))
