# cardiosynth — API reference

Generated from cardiosynth 0.1.0 by `tools/gen_api_docs.py`. Do not edit by hand; run the generator.

This is the exhaustive, mechanical reference: every public object, every dataclass field, every default. For the narrative explanation of *why* the library is shaped this way, read the [README](../README.md). For interactive equivalents, use `cs.help()`, `cs.options()` and `cs.describe()`.

---

## Top-level exports

`import cardiosynth as cs` gives you the names below. `__version__` is currently `'0.1.0'`.

```
  simulate, scenario, SCENARIOS, ECG
  ECGSynthesizer, MONTAGES, Patient, Intervals
  ConductionDefect, STTLesion, Electrolytes, Hypertrophy
  Preexcitation, Pacemaker, ArtifactSpec, AcquisitionSpec
  RhythmSpec, AVNodeModel, SinusModel, EctopyModel
  ConductionEngine, Activation, TERRITORY, territory_vector
  lead_vectors, VENTRICULAR_SITES, normal_values, qt_from_qtc
  qtc_from_qt, help, options, describe
  SCENARIO_NOTES, plot, plot_rhythm_strip, generate_dataset
  to_csv, to_wfdb, write_annotations, __version__
```

---

## Modules

### `cardiosynth.geometry`

*Coordinates, lead vectors, and myocardial territories.*

> Coordinate system, lead field vectors, and anatomical direction vectors.

#### `unit(v) -> 'np.ndarray'`

Normalise to a unit 3-vector (zero vectors are returned unchanged).

#### `frontal(angle_deg: 'float', z: 'float' = 0.0) -> 'np.ndarray'`

Unit vector at `angle_deg` on the hexaxial reference system.

0 deg = lead I (patient left), +90 deg = aVF (inferior),
-30 deg = aVL, -150 deg = aVR.

#### `spherical(frontal_deg: 'float', transverse_deg: 'float') -> 'np.ndarray'`

Direction from a frontal-plane angle and a transverse (horizontal)
plane angle. transverse_deg: 0 = left (V6), +90 = anterior, 180 = right,
-90 = posterior.

#### `frontal_axis_deg(v) -> 'float'`

Frontal-plane axis of a vector, in hexaxial degrees.

#### `lead_vectors(rotation_deg: 'float' = 0.0, vertical_shift: 'float' = 0.0, frontal_gain: 'float' = 0.62, precordial_gain: 'float' = 1.0, include_extra: 'bool' = False) -> 'dict[str, np.ndarray]'`

Build the lead vector set.

Parameters
----------
rotation_deg
    Cardiac rotation about the long axis. Positive = counter-clockwise as
    viewed from below (clockwise rotation of transition zone toward V6 is
    negative). Shifts R-wave progression exactly the way body habitus,
    COPD, or RV dilatation do.
vertical_shift
    Positive moves the effective electrode row caudal relative to the
    heart (horizontal / high-diaphragm heart).

#### `territory_vector(name: 'str', culprit: 'str | None' = None, blend: 'float' = 0.5) -> 'np.ndarray'`

Direction vector for a named territory, optionally biased toward the
signature of a culprit artery.

**`LEAD_NAMES`** — `I`, `II`, `III`, `aVR`, `aVL`, `aVF`, `V1`, `V2`, `V3`, `V4`, `V5`, `V6`

**`LIMB_LEADS`** — `I`, `II`, `III`, `aVR`, `aVL`, `aVF`

**`PRECORDIAL_LEADS`** — `V1`, `V2`, `V3`, `V4`, `V5`, `V6`

**`EXTRA_LEADS`** — `V3R`, `V4R`, `V7`, `V8`, `V9`

**`TERRITORY`** — 17 entries: `septal`, `anterior`, `anteroseptal`, `apical`, `anterolateral`, `lateral`, `high_lateral`, `inferior`, `inferolateral`, `inferoseptal`, `posterior`, `inferobasal`, `right_ventricle`, `rv_outflow`, `subendocardial`, `global`, `pericardial`

---

### `cardiosynth.waves`

*Pure wave primitives. Nothing here knows what a heart is.*

> Elementary time-domain basis functions used to build dipole trajectories.

#### `gauss(t: 'np.ndarray', centre: 'float', sigma: 'float') -> 'np.ndarray'`

Unit-height Gaussian -- the primitive every wave is built from.

#### `skew_gauss(t: 'np.ndarray', centre: 'float', sigma: 'float', skew: 'float' = 0.0) -> 'np.ndarray'`

Gaussian whose width varies smoothly across the peak.

skew > 0 -> slower downstroke (fat right tail), the normal T-wave shape is
skew < 0 (slow rise, brisk fall) in the *ascending limb* sense used here.

#### `notched(t: 'np.ndarray', centre: 'float', sigma: 'float', split: 'float', ratio: 'float' = 1.0) -> 'np.ndarray'`

Two overlapping gaussians -- notched/bifid waves (P mitrale, rSR').

#### `smoothstep(t: 'np.ndarray', t0: 'float', t1: 'float') -> 'np.ndarray'`

C1-continuous 0->1 ramp between t0 and t1.

#### `half_cosine(t: 'np.ndarray', t0: 'float', t1: 'float') -> 'np.ndarray'`

Raised-cosine window, 0 outside [t0, t1], 1 at the midpoint.

#### `ramp_plateau(t: 'np.ndarray', t_on: 'float', t_rise: 'float', t_hold: 'float', t_fall: 'float') -> 'np.ndarray'`

Rise, hold, decay -- the shape of an injury-current ST plateau.

---

### `cardiosynth.conduction`

*The activation engine. No knowledge of waveforms.*

> Electrophysiological activation engine.

#### `Activation`

One depolarisation of one chamber.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `t` | `float` | *required* | s, onset of depolarisation |
| `chamber` | `'atrium' \| 'ventricle'` | *required* |  |
| `origin` | `str` | *required* |  |
| `site` | `str \| None` | `None` | ventricular ectopic origin site |
| `aberrant` | `bool` | `False` | rate-related BBB on this beat |
| `premature` | `bool` | `False` |  |
| `fusion` | `float` | `0.0` | 0 = pure, 1 = fully the other src |
| `coupling` | `float \| None` | `None` | s, from previous same-chamber |
| `meta` | `dict` | `{}` |  |

#### `AVNodeModel`

The AV node, as a decremental recovery curve.

    AH = ah_min + ah_gain * exp(-(recovery - ERP) / tau)

This one equation is the source of most of the library's emergent rhythm
behaviour. Longer `tau` and larger `ah_gain` relative to the drive
cycle length produce Wenckebach; a long `erp_ms` with a fibrillating
atrium produces a controlled ventricular response; a short one produces
RVR. `infranodal` moves the block below the node, which is why Mobitz II
drops beats without prior PR lengthening while Wenckebach cannot.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `ah_min_ms` | `float` | `68.0` | fastest possible nodal conduction |
| `ah_gain_ms` | `float` | `90.0` | depth of the decremental curve |
| `tau_ms` | `float` | `150.0` | recovery time constant |
| `erp_ms` | `float` | `290.0` | effective refractory period |
| `erp_rate_adapt` | `float` | `0.16` | ERP shortens with faster drive |
| `infranodal` | `'normal' \| 'mobitz2' \| 'complete'` | `'normal'` |  |
| `infranodal_block_ratio` | `int` | `2` | for mobitz2: conduct 1 of every N |
| `infranodal_block_prob` | `float` | `0.0` | or block stochastically |
| `complete_block` | `bool` | `False` |  |
| `va_conduction` | `bool` | `False` | retrograde conduction to the atria |
| `va_time_ms` | `float` | `110.0` |  |

| Method | Summary |
| --- | --- |
| `conduction_time(recovery_s: 'float', drive_cl_s: 'float') -> 'Optional[float]'` | Return AH interval in seconds, or None if the impulse is blocked. |

#### `SinusModel`

The sinus node as an oscillator with realistic cycle-length variation.

`hrv_sd_ms` is beat-to-beat noise; `rsa_amplitude_ms` adds respiratory
sinus arrhythmia at `resp_rate`, which is what makes a young person's
strip look convincingly alive. `pause_probability` produces sinus arrest
/ SA exit block, which then triggers escape beats downstream.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `rate` | `float` | `75.0` | bpm |
| `hrv_sd_ms` | `float` | `22.0` | short-term beat-to-beat variability |
| `rsa_amplitude_ms` | `float` | `0.0` | respiratory sinus arrhythmia depth |
| `resp_rate` | `float` | `14.0` | breaths/min, drives RSA |
| `irregularity` | `float` | `0.0` | 0..1 extra chaotic variation |
| `pause_probability` | `float` | `0.0` | sinus arrest / SA exit block |
| `pause_factor` | `float` | `2.4` | pause length as multiple of the RR |
| `drift_ms` | `float` | `0.0` | slow wandering of the cycle length |

#### `EctopyModel`

Premature atrial and ventricular beats.

`pattern` covers the named couplings (bigeminy, trigeminy, couplet,
nsvt). `pvc_sites` selects the origin, which determines the QRS axis and
bundle-branch morphology of the ectopic beat rather than being drawn
separately -- an RV apical PVC is LBBB-shaped because the wavefront leaves
from there. `multifocal` rotates through the sites.
`pac_aberrancy_erp_ms` is the His-Purkinje ERP that produces Ashman
aberrancy on short-coupled PACs after a long cycle.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `pac_per_min` | `float` | `0.0` |  |
| `pvc_per_min` | `float` | `0.0` |  |
| `pattern` | `'random' \| 'bigeminy' \| 'trigeminy' \| 'quadrigeminy' \| 'couplet' \| 'nsvt'` | `'random'` |  |
| `pvc_coupling_ms` | `float` | `460.0` |  |
| `pvc_coupling_jitter_ms` | `float` | `40.0` |  |
| `pvc_sites` | `tuple` | `('rv_apex',)` |  |
| `multifocal` | `bool` | `False` |  |
| `r_on_t` | `bool` | `False` | allow very short coupling |
| `nsvt_beats` | `int` | `5` |  |
| `nsvt_rate` | `float` | `170.0` |  |
| `pac_coupling_ms` | `float` | `480.0` |  |
| `pac_aberrancy_erp_ms` | `float` | `300.0` | His-Purkinje ERP -> Ashman's |

#### `RhythmSpec`

Top-level description of the underlying rhythm.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `name` | `str` | `'sinus'` |  |
| `rate` | `float \| None` | `None` | meaning depends on `name` |
| `atrial_rate` | `float \| None` | `None` |  |
| `regularity` | `float` | `1.0` | 1.0 = perfectly regular, 0 = chaotic |
| `junctional_escape_rate` | `float` | `42.0` |  |
| `ventricular_escape_rate` | `float` | `32.0` |  |
| `vt_site` | `str` | `'rv_apex'` |  |
| `polymorphic` | `bool` | `False` |  |
| `torsades` | `bool` | `False` |  |

#### `ConductionEngine`

Turns a RhythmSpec + element models into an Activation timeline.

| Method | Summary |
| --- | --- |
| `run(duration: 'float') -> 'list[Activation]'` | Produce the Activation timeline for `duration` seconds. |

---

### `cardiosynth.morphology`

*Activations to dipole vectors.*

> Dipole morphology.

#### `Bump`

One Gaussian contribution to the dipole trajectory.

A wave is a sum of these. `direction` is a unit 3-vector, `amp` the
dipole magnitude, so the deflection any lead sees is `amp * (direction
dot lead_vector)` -- which is why the same Bump can be upright in II and
inverted in aVR without either being specified.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `t` | `float` | *required* | peak time, s, relative to wave onset |
| `sigma` | `float` | *required* | s |
| `amp` | `float` | *required* | dipole magnitude (mV at unit lead vector) |
| `direction` | `ndarray` | *required* |  |
| `skew` | `float` | `0.0` |  |

#### `Plateau`

A sustained dipole offset -- the ST segment.

Rises over `t_rise`, holds for `t_hold`, decays over `t_fall`.
`shape` selects the contour (concave, convex, horizontal, upsloping,
downsloping, tombstone, sagging).

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `t0` | `float` | *required* |  |
| `t_rise` | `float` | *required* |  |
| `t_hold` | `float` | *required* |  |
| `t_fall` | `float` | *required* |  |
| `amp` | `float` | *required* |  |
| `direction` | `ndarray` | *required* |  |
| `shape` | `str` | `'horizontal'` |  |

#### `BeatMorphology`

The complete dipole description of one beat, before projection.

Carries the Bumps and Plateaus that make up P, QRS and T, plus the
fiducial times (`qrs_onset`, `t_offset`, ...) that become the
per-beat ground truth, and `label` (N/V/A/P/F/E).

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `bumps` | `list[Bump]` | `[]` |  |
| `plateaus` | `list[Plateau]` | `[]` |  |
| `qrs_onset` | `float` | `0.0` |  |
| `qrs_duration` | `float` | `0.09` |  |
| `p_onset` | `float \| None` | `None` |  |
| `p_duration` | `float` | `0.1` |  |
| `t_onset` | `float \| None` | `None` |  |
| `t_offset` | `float \| None` | `None` |  |
| `spike_mv` | `float` | `0.0` |  |
| `label` | `str` | `'N'` |  |

#### `build_atrial(origin: 'str', hyper, p_axis_deg: 'float', p_dur: 'float', k_mmol: 'float' = 4.2, amp_scale: 'float' = 1.0) -> 'BeatMorphology'`

Right atrium activates first (rightward, anterior, inferior), the left
atrium ~30 ms later (leftward, posterior, inferior). RAE amplifies the
first, LAE amplifies and delays the second -- which is why RAE gives a
tall peaked P in II and LAE a notched P in II with a deep terminal
negativity in V1, without either being drawn.

#### `build_qrs(*, activation, patient, defect, hyper, preexc, intervals, axis_deg: 'float', qrs_ms: 'float', amp_scale: 'float', lesions: 'Sequence', k_mmol: 'float', high_rate: 'bool') -> 'BeatMorphology'`

Build the QRS dipole for one beat.

Starts from the normal septal/free-wall/basal sequence for the patient's
age and axis, then applies, in order: ectopic or paced origin site,
bundle-branch and fascicular block, pre-excitation, hypertrophy,
infarct Q waves, and potassium effect on QRS width. Each acts on the
vector sequence, so combinations compose without enumeration.

#### `build_repolarisation(*, qrs: 'BeatMorphology', qrs_end: 'float', qt: 'float', t_axis_deg: 'float', amp_scale: 'float', lesions: 'Sequence', electro, hyper, defect, beat_label: 'str', discordance: 'float') -> 'None'`

Append ST and T components to `qrs` in place.

`discordance` (0..1) is how strongly repolarisation should be driven by the
*terminal depolarisation vector* rather than by the primary T axis. Any
condition that grossly disturbs activation sequence -- BBB, ventricular
ectopy, pacing, severe LVH, pre-excitation -- raises it, which is exactly
the classical rule that the T wave opposes the terminal QRS. It is one
number here rather than a table of per-lead expectations.

**`VENTRICULAR_SITES`** — 11 entries: `rv_apex`, `rv_outflow`, `rv_free_wall`, `rv_inflow`, `lv_apex`, `lv_lateral`, `lv_posterior`, `lv_anterior`, `lv_septal`, `lv_basal`, `epicardial_lv`

**`ST_SHAPES`** — 7 entries: `horizontal`, `concave`, `convex`, `tombstone`, `upsloping`, `downsloping`, `sagging`

---

### `cardiosynth.demographics`

*Age- and sex-dependent normal values.*

> Age- and sex-dependent normal values.

#### `normal_values(age_years: 'float', sex: 'str' = 'unspecified', habitus: 'str' = 'normal') -> 'dict'`

Normative intervals and amplitudes for an age and sex.

Returns a dict with `rate`, `pr_ms`, `qrs_ms`, `qtc_ms`,
`axis_deg` (frontal QRS axis), `p_axis_deg`, `t_axis_deg`,
`p_duration_ms`, `j_point_mv`, `amp_scale`, `juvenile_t`
(persistent juvenile T-wave inversion), and `rv_force` -- the
right-ventricular contribution, which is high in neonates and is why
infant ECGs are right-axis with a dominant V1 R wave rather than that
being a special case.

Interpolated from a table spanning 0-95 years; habitus scales amplitude
(obesity attenuates, thin habitus exaggerates).

#### `qt_from_qtc(qtc_ms: 'float', rr_s: 'float', formula: 'str' = 'bazett') -> 'float'`

Un-correct a QTc back to a measured QT at cycle length `rr_s`.

`formula`: bazett, fridericia, framingham or hodges.

#### `qtc_from_qt(qt_ms: 'float', rr_s: 'float', formula: 'str' = 'bazett') -> 'float'`

Rate-correct a measured QT. `formula`: bazett, fridericia,
framingham or hodges.

---

### `cardiosynth.config`

*User-facing parameter objects.*

> User-facing configuration objects.

#### `Patient`

Who is attached to the machine, and how.

Age and sex drive the normative intervals, axis and amplitudes
(`normal_values`), so a 3-year-old is right-axis with a
dominant V1 R wave without any extra flags. `body_habitus` scales
amplitude -- obesity attenuates, thin habitus exaggerates.

`cardiac_rotation_deg` rotates the heart in the transverse plane
(positive = counter-clockwise, moving the precordial transition toward
V1). `electrode_placement_error` simulates the technical faults worth
training a reader to catch: limb-lead reversals and high/low precordial
placement, both of which produce internally consistent but wrong
tracings.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `age_years` | `float` | `45.0` |  |
| `sex` | `'male' \| 'female' \| 'unspecified'` | `'unspecified'` |  |
| `height_cm` | `float \| None` | `None` |  |
| `weight_kg` | `float \| None` | `None` |  |
| `body_habitus` | `'normal' \| 'thin' \| 'obese' \| 'pregnant' \| 'barrel_chest'` | `'normal'` |  |
| `cardiac_rotation_deg` | `float` | `0.0` |  |
| `electrode_placement_error` | `'none' \| 'la_ra_swap' \| 'high_precordial' \| 'low_precordial' \| 'll_ra_swap' \| 'v1v2_high' \| None` | `'none'` |  |

#### `Intervals`

Any value left as None is derived from rate, age and sex.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `pr_ms` | `float \| None` | `None` | overrides the AV node output |
| `qrs_ms` | `float \| None` | `None` |  |
| `qt_ms` | `float \| None` | `None` |  |
| `qtc_ms` | `float \| None` | `None` | preferred over qt_ms |
| `qtc_formula` | `'bazett' \| 'fridericia' \| 'framingham' \| 'hodges'` | `'bazett'` |  |
| `p_duration_ms` | `float \| None` | `None` |  |
| `qt_adaptation_tau_s` | `float` | `90.0` | QT lags an RR change (real hysteresis) |
| `frontal_axis_deg` | `float \| None` | `None` |  |
| `t_axis_deg` | `float \| None` | `None` |  |
| `p_axis_deg` | `float \| None` | `None` |  |

#### `ConductionDefect`

Intraventricular conduction abnormalities.

These act on the *activation sequence*, not on a drawn waveform, so
combining `rbbb` with `lafb` produces genuine bifascicular block, and
combining either with an infarct territory keeps the reciprocal changes
and Q waves correct. `rate_related` makes the block appear only above
`rate_threshold`, giving rate-dependent aberrancy.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `bundle_branch` | `'none' \| 'rbbb' \| 'lbbb' \| 'incomplete_rbbb' \| 'incomplete_lbbb' \| 'ivcd' \| None` | `None` |  |
| `fascicular` | `'none' \| 'lafb' \| 'lpfb' \| None` | `None` |  |
| `rate_related` | `bool` | `False` | only manifest above a rate threshold |
| `rate_threshold` | `float` | `110.0` |  |
| `brugada_type` | `1 \| 2 \| 3 \| None` | `None` |  |
| `epsilon_wave` | `bool` | `False` | ARVC |
| `osborn_j_wave` | `float` | `0.0` | mV, hypothermia |

#### `STTLesion`

One repolarisation abnormality. Several may be combined; their vectors
add, so reciprocal changes and overlapping territories resolve
automatically.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `kind` | `'st_elevation' \| 'st_depression' \| 't_inversion' \| 'hyperacute_t' \| 'flattening' \| 'wellens_a' \| 'wellens_b' \| 'de_winter' \| 'pericarditis' \| ... (12 values)` | `'st_elevation'` |  |
| `territory` | `str` | `'anterior'` |  |
| `magnitude_mv` | `float` | `0.2` |  |
| `shape` | `'concave' \| 'convex' \| 'horizontal' \| 'upsloping' \| 'downsloping' \| 'tombstone' \| 'sagging'` | `'concave'` |  |
| `culprit_artery` | `str \| None` | `None` |  |
| `q_waves` | `float` | `0.0` | 0..1 fraction of local activation force lost |
| `reciprocal_gain` | `float` | `1.0` |  |
| `t_magnitude_mv` | `float \| None` | `None` |  |
| `evolution` | `'hyperacute' \| 'acute' \| 'subacute' \| 'old' \| None` | `None` |  |

#### `Electrolytes`

Serum electrolytes and digoxin effect.

Potassium acts on repolarisation and, at higher levels, on conduction:
peaked T waves give way to PR prolongation, P-wave loss, QRS widening and
ultimately a sine wave, as a continuum rather than as discrete stages.
Calcium moves the ST segment and hence the QT; magnesium modulates
susceptibility to torsades. `digoxin_effect` (0-1) produces the sagging
"reverse tick" ST depression.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `potassium_mmol` | `float` | `4.2` |  |
| `calcium_mmol` | `float` | `2.35` | total serum calcium |
| `magnesium_mmol` | `float` | `0.9` |  |
| `digoxin_effect` | `float` | `0.0` | 0..1 |

#### `Hypertrophy`

Chamber enlargement, each 0-1 in severity.

`lvh`/`rvh` scale and re-direct the ventricular vectors, so voltage
criteria and the precordial pattern follow rather than being asserted.
`lae`/`rae` alter the two atrial sub-vectors, producing P mitrale and
P pulmonale respectively -- including the biphasic P in V1. `strain`
adds the secondary ST-T change that accompanies severe LVH, which is the
finding most often confused with ischaemia; `hcm` gives the
septal-dominant pattern with deep narrow lateral Q waves.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `lvh` | `float` | `0.0` | 0..1 severity |
| `rvh` | `float` | `0.0` |  |
| `lae` | `float` | `0.0` |  |
| `rae` | `float` | `0.0` |  |
| `strain` | `bool` | `True` | secondary ST-T change with severe LVH |
| `hcm` | `float` | `0.0` | septal-dominant pattern |

#### `Preexcitation`

Ventricular pre-excitation over an accessory pathway (WPW).

`pathway` sets where the bypass tract inserts, which determines the
delta-wave axis and the pseudo-infarct pattern -- a left lateral pathway
gives a positive delta in V1 and can mimic posterior infarction.
`delta_fraction` (0-1) is the degree of fusion between the pathway and
normal AV nodal conduction, so partial pre-excitation shortens PR and
slurs the upstroke without fully widening the QRS.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `present` | `bool` | `False` |  |
| `pathway` | `'left_lateral' \| 'left_posteroseptal' \| 'right_lateral' \| 'right_anteroseptal' \| 'posteroseptal'` | `'left_lateral'` |  |
| `delta_fraction` | `float` | `0.5` | degree of ventricular pre-excitation |

#### `Pacemaker`

Cardiac pacing.

`mode` is the standard NBG code (AAI, VVI, DDD, BiV). `lead_site`
determines the paced QRS morphology, since a paced beat is just an
ectopic beat with a spike in front of it -- RV apical pacing is
LBBB-shaped for the same reason an RV apical PVC is.
`capture_failure_prob` produces spikes with no following complex,
`sensing_failure_prob` produces spikes landing on intrinsic beats;
both are the malfunctions worth having labelled examples of.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `mode` | `'none' \| 'VVI' \| 'AAI' \| 'DDD' \| 'BiV' \| None` | `None` |  |
| `base_rate` | `float` | `60.0` |  |
| `spike_mv` | `float` | `0.9` |  |
| `capture_failure_prob` | `float` | `0.0` |  |
| `sensing_failure_prob` | `float` | `0.0` |  |
| `lead_site` | `str` | `'rv_apex'` |  |

#### `ArtifactSpec`

All noise is injected at the *electrode* level, then propagated through
the lead network, so an artefact on LA correctly appears in I, III, aVL and
aVR but never in II.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `motion` | `float` | `0.0` | 0..1 gross patient/vehicle motion |
| `baseline_wander_mv` | `float` | `0.05` |  |
| `respiration_rate` | `float` | `14.0` |  |
| `emg_uv` | `float` | `12.0` | muscle tremor RMS |
| `tremor_hz` | `float \| None` | `None` | e.g. 5 for parkinsonian tremor |
| `powerline_uv` | `float` | `8.0` |  |
| `powerline_hz` | `float` | `60.0` |  |
| `white_uv` | `float` | `6.0` |  |
| `electrode_pop_per_min` | `float` | `0.0` |  |
| `loose_leads` | `Sequence[str]` | `()` | e.g. ("RA", "V3") |
| `lead_off` | `Sequence[str]` | `()` |  |
| `cpr_rate` | `float` | `0.0` | compressions/min, 0 = off |
| `cpr_depth_mv` | `float` | `0.9` |  |
| `transport_vibration` | `float` | `0.0` | ambulance road noise |
| `ac_notch_applied` | `bool` | `False` |  |

#### `AcquisitionSpec`

How the machine records the signal.

`bandwidth` matters clinically: `monitor` mode's 0.5 Hz high-pass
measurably flattens ST segments relative to `diagnostic`, which is the
mechanism behind "the monitor showed 1 mm, the 12-lead showed 3 mm". You
can generate matched pairs of the same underlying infarct through both
filters. `adc_bits` makes quantisation visible at low bit depths,
`montage` selects a preset lead set, and `leads` overrides it (extra
leads V7-V9, V3R-V6R are available).

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `fs` | `float` | `500.0` |  |
| `duration_s` | `float` | `10.0` |  |
| `leads` | `Sequence[str] \| None` | `None` | default = standard 12 |
| `montage` | `'12lead' \| '3lead' \| '5lead' \| 'ems3' \| 'custom'` | `'12lead'` |  |
| `bandwidth` | `'diagnostic' \| 'monitor' \| 'ambulatory' \| 'st_monitor' \| 'none'` | `'diagnostic'` |  |
| `adc_bits` | `int \| None` | `None` | e.g. 12 -> quantisation visible |
| `adc_range_mv` | `float` | `10.0` |  |
| `calibration_mm_per_mv` | `float` | `10.0` |  |

---

### `cardiosynth.artifact`

*Electrode-level noise and acquisition effects.*

> Artifact model.

#### `electrode_noise(spec, fs: 'float', n: 'int', rng: 'np.random.Generator') -> 'dict[str, np.ndarray]'`

Generate the noise present at each electrode.

Returns `{electrode_name: ndarray}` covering baseline wander with
respiration, EMG, tremor, powerline hum, white noise, electrode pops,
gross motion, transport vibration, CPR compressions, and lead-off
saturation. Propagate it with `to_lead_noise`.

#### `to_lead_noise(en: 'dict[str, np.ndarray]', leads) -> 'dict[str, np.ndarray]'`

Propagate electrode noise into lead noise.

#### `apply_bandwidth(x: 'np.ndarray', fs: 'float', mode: 'str') -> 'np.ndarray'`

Emulate the recorder's frequency response.

Worth taking seriously: 'monitor' mode's 0.5 Hz high-pass is exactly what
distorts ST segments and is why ST measurement off a monitor strip is
unreliable. Modelling it lets you generate matched diagnostic/monitor
pairs of the same underlying event.

#### `quantise(x: 'np.ndarray', bits: 'int', full_scale_mv: 'float') -> 'np.ndarray'`

Apply ADC quantisation -- visible stair-stepping at low bit depths.

**`ELECTRODES`** — `RA`, `LA`, `LL`, `RL`, `V1`, `V2`, `V3`, `V4`, `V5`, `V6`

---

### `cardiosynth.synth`

*Assembly: activations plus morphology to lead signals.*

> Top-level synthesis: activations -> dipole -> leads -> signal.

#### `ECG`

A finished recording plus its ground truth.

Attributes
----------
signal : ndarray (n_leads, n_samples), millivolts.
leads : lead names, in the same order as the rows of `signal`.
fs : sampling rate, Hz.
beats : one dict per beat, the per-beat ground truth. Keys include
    `t` (QRS onset, s), `label` (N/V/A/P/F/E), `origin`,
    `rr`, `pr_ms`, `qrs_ms`, `qt_ms`, `qtc_ms`,
    `premature`, `aberrant`, `fusion`, `site`,
    `j_point_t`, `t_offset_t`.
vcg : ndarray (3, n_samples), the underlying dipole in
    (x=left, y=inferior, z=posterior). Every lead is a projection of
    this, so it is the most faithful object in the recording.
meta : the resolved parameters actually used (rhythm name, patient,
    acquisition, lesion list), for reproducibility.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `signal` | `ndarray` | *required* | (n_leads, n_samples), mV |
| `leads` | `list[str]` | *required* |  |
| `fs` | `float` | *required* |  |
| `beats` | `list[dict]` | `[]` |  |
| `vcg` | `ndarray \| None` | `None` | (3, n_samples) |
| `meta` | `dict` | `{}` |  |

| Method | Summary |
| --- | --- |
| `duration` *(property)* | Length of the recording in seconds. |
| `lead(name: 'str') -> 'np.ndarray'` | Return one lead by name, e.g. `ecg.lead("V4")`. |
| `to_dataframe()` | Return a pandas DataFrame with a `time_s` column plus one column per lead. Requires pandas. |
| `save_npz(path)` | Save signal, fs, lead names and VCG to a compressed `.npz`. |
| `measurements() -> 'dict'` | Population summary of the ground-truth per-beat measurements. |

#### `ECGSynthesizer`

Assemble a full recording from a set of physiological descriptions.

| Method | Summary |
| --- | --- |
| `synthesize() -> 'ECG'` | Run the full pipeline and return an `ECG`. |

**`MONTAGES`** — 4 entries: `12lead`, `5lead`, `3lead`, `ems3`

---

### `cardiosynth.api`

*One-call generation and the named scenarios.*

> Convenience layer: one-call generation and named clinical scenarios.

#### `simulate(rhythm: 'str' = 'sinus', rate: 'float | None' = None, *, age: 'float' = 45.0, sex: 'str' = 'unspecified', duration: 'float' = 10.0, fs: 'float' = 500.0, montage: 'str' = '12lead', leads: 'Optional[Sequence[str]]' = None, regularity: 'float' = 1.0, motion: 'float' = 0.0, seed: 'Optional[int]' = None, **kw) -> 'ECG'`

Generate a recording.

Everything past the common arguments is passed through as keyword blocks:
`intervals=`, `defect=`, `hypertrophy=`, `lesions=`, `electrolytes=`,
`av=`, `ectopy=`, `sinus=`, `artifact=`, `preexcitation=`, `pacemaker=`,
`patient=`.

#### `scenario(name: 'str', **overrides) -> 'ECG'`

Generate a named scenario, with any keyword overridden.

**`SCENARIOS`** — 34 entries: `normal`, `inferior_stemi`, `anterior_stemi`, `lateral_stemi`, `posterior_mi`, `nstemi`, `de_winter`, `wellens`, `pericarditis`, `hyperkalemia`, `hypokalemia`, `afib_rvr`, `afib_controlled`, `flutter_2to1`, `wenckebach`, `mobitz_ii`, `complete_heart_block`, `vt_monomorphic`, `torsades`, `vfib`, `asystole_with_cpr`, `svt`, `wpw`, `lbbb`, `rbbb`, `bifascicular`, `lvh_strain`, `brugada`, `hypothermia`, `paced_vvi`, `pvc_bigeminy`, `nsvt`, `pediatric_normal`, `neonate_normal`

---

### `cardiosynth.render`

*Rendering onto true clinical ECG paper.*

> Render an ECG onto standard graph paper (25 mm/s, 10 mm/mV).

#### `plot(ecg, layout: 'str' = '3x4+1', rhythm_lead: 'str' = 'II', seconds: 'float | None' = None, title: 'str' = '', path: 'str | None' = None, row_mv: 'float' = 4.0, dpi: 'int' = 150)`

Draw the recording.

layout: '3x4+1' (clinical standard), 'stacked' (all leads full width),
or 'single'.

#### `plot_rhythm_strip(ecg, lead: 'str' = 'II', seconds: 'float | None' = None, path: 'str | None' = None, dpi: 'int' = 150)`

Render a single continuous lead on ECG paper -- the monitor view.

---

### `cardiosynth.dataset`

*Bulk generation and export.*

> Bulk generation and export.

#### `to_csv(ecg: 'ECG', path: 'str | Path') -> 'Path'`

Write the recording as CSV: a `time_s` column plus one per lead.

#### `to_wfdb(ecg: 'ECG', record_name: 'str', directory: 'str | Path' = '.', gain: 'float' = 1000.0) -> 'Path'`

Write a WFDB-format record (.hea/.dat) without requiring the wfdb
package: 16-bit signed, one gain for all channels.

#### `write_annotations(ecg: 'ECG', path: 'str | Path') -> 'Path'`

Write the full ground truth as JSON: resolved parameters, summary
measurements, and the per-beat record list.

#### `generate_dataset(n: 'int', out_dir: 'str | Path', *, scenarios: 'Optional[Sequence[str]]' = None, weights: 'Optional[Sequence[float]]' = None, duration: 'float' = 10.0, fs: 'float' = 500.0, artifact_severity: 'float' = 1.0, fmt: 'str' = 'npz', seed: 'int' = 0) -> 'Path'`

Generate `n` labelled recordings and an index CSV.

fmt: 'npz' | 'csv' | 'wfdb'

#### `randomise_patient(rng: 'np.random.Generator') -> 'Patient'`

Draw a plausible patient (age, sex, habitus, cardiac rotation, and an
occasional electrode misplacement) for dataset augmentation.

#### `randomise_artifact(rng: 'np.random.Generator', severity: 'float' = 1.0) -> 'ArtifactSpec'`

Draw an ArtifactSpec. `severity` scales the whole picture: ~0.3 is a
quiet clinic 12-lead, 1.0 a typical ward monitor, >1.5 a moving
ambulance.

---

### `cardiosynth.help`

*The built-in help system.*

> Built-in help.

#### `help(topic: 'str | None' = None) -> 'None'`

Print the library overview, or one topic.

`cs.help()` lists the topics; `cs.help("rhythms")` prints one. A
scenario name is also accepted and forwards to `describe`.

#### `options(name: 'str | None' = None, *, quiet: 'bool' = False)`

Print (and return) the valid values for enumerated parameters.

`cs.options()` lists every enumerated field in the library.
`cs.options("territory")` shows one. Matching is by substring, so
`cs.options("shape")` finds `st_shape`.

#### `describe(name: 'str', *, quiet: 'bool' = False) -> 'dict'`

Show what a named scenario actually sets, and return its parameters.

Scenarios have no privileged code path -- what you see here is exactly
what you could pass to `simulate` yourself.

**`TOPICS`** — 11 entries: `architecture`, `quickstart`, `rhythms`, `lesions`, `artifact`, `leads`, `ground_truth`, `datasets`, `combining`, `limitations`, `scenarios`

**`SCENARIO_NOTES`** — 34 entries: `normal`, `inferior_stemi`, `anterior_stemi`, `lateral_stemi`, `posterior_mi`, `nstemi`, `de_winter`, `wellens`, `pericarditis`, `hyperkalemia`, `hypokalemia`, `afib_rvr`, `afib_controlled`, `flutter_2to1`, `wenckebach`, `mobitz_ii`, `complete_heart_block`, `vt_monomorphic`, `torsades`, `vfib`, `asystole_with_cpr`, `svt`, `wpw`, `lbbb`, `rbbb`, `bifascicular`, `lvh_strain`, `brugada`, `hypothermia`, `paced_vvi`, `pvc_bigeminy`, `nsvt`, `pediatric_normal`, `neonate_normal`

---

## Scenario catalogue

Every scenario is a bundle of ordinary parameters; `cs.describe(name)` prints the exact `simulate()` call it is equivalent to.

| Scenario | What it is |
| --- | --- |
| `afib_controlled` | Same atrial source, long AV nodal ERP, rate ~70. |
| `afib_rvr` | Fibrillatory baseline, irregularly irregular ~150/min. |
| `anterior_stemi` | Proximal LAD: tombstone elevation V2-V4 with Q waves. |
| `asystole_with_cpr` | Flat underlying signal with CPR compression artifact -- the classic false-organised-rhythm. |
| `bifascicular` | RBBB plus left anterior fascicular block. |
| `brugada` | Type 1 coved elevation in V1-V2. |
| `complete_heart_block` | AV dissociation with a ventricular escape rhythm; two uncoupled oscillators. |
| `de_winter` | Upsloping depression with tall symmetric T waves; LAD equivalent. |
| `flutter_2to1` | 300/min atrial flutter conducting 2:1 at ~150. |
| `hyperkalemia` | Peaked T waves, PR prolongation, QRS widening. |
| `hypokalemia` | ST depression, flattened T, prominent U wave, long QU. |
| `hypothermia` | Bradycardia with Osborn J waves and long intervals. |
| `inferior_stemi` | RCA occlusion: III > II elevation, reciprocal aVL depression, RV extension, vagally-mediated AV delay. |
| `lateral_stemi` | Circumflex/OM: elevation I, aVL, V5-V6. |
| `lbbb` | Left bundle branch block, QRS ~150 ms with discordant ST-T. |
| `lvh_strain` | Voltage criteria with secondary lateral ST-T change. |
| `mobitz_ii` | Infranodal block: dropped beats with constant PR. |
| `neonate_normal` | Normal neonate: marked right ventricular dominance. |
| `normal` | Sinus rhythm, no abnormality. The calibration reference. |
| `nstemi` | Global subendocardial ischaemia: widespread depression with aVR elevation. |
| `nsvt` | Short runs of non-sustained VT. |
| `paced_vvi` | Ventricular pacing from the RV apex, LBBB-shaped. |
| `pediatric_normal` | Normal for a young child: faster, right-axis, dominant V1 R wave. |
| `pericarditis` | Diffuse concave elevation with PR-segment depression. |
| `posterior_mi` | True posterior: horizontal ST *depression* V1-V3 with tall R waves -- emerges from the projection. |
| `pvc_bigeminy` | Every other beat ventricular. |
| `rbbb` | Right bundle branch block, rSR' in V1, wide S in I and V6. |
| `svt` | Narrow-complex tachycardia ~180 with retrograde atrial activation. |
| `torsades` | Polymorphic VT with twisting axis on a long-QT substrate. |
| `vfib` | Disorganised fibrillatory activity, no organised complexes. |
| `vt_monomorphic` | Sustained monomorphic VT with underlying sinus, so capture and fusion beats can occur. |
| `wellens` | Biphasic/deeply inverted precordial T waves, pain-free. |
| `wenckebach` | Progressive PR lengthening to a dropped beat, emergent from the AV nodal recovery curve. |
| `wpw` | Pre-excitation over a left lateral pathway: short PR, delta wave, pseudo-infarct pattern. |

---

## Enumerated vocabularies

The same content as `cs.options()`, which also returns these as a dict for use in your own tests.

- **AVNodeModel.infranodal** — `normal`, `mobitz2`, `complete`
- **AcquisitionSpec.bandwidth** — `diagnostic`, `monitor`, `ambulatory`, `st_monitor`, `none`
- **AcquisitionSpec.montage** — `12lead`, `3lead`, `5lead`, `ems3`, `custom`
- **ConductionDefect.brugada_type** — `1`, `2`, `3`
- **ConductionDefect.bundle_branch** — `none`, `rbbb`, `lbbb`, `incomplete_rbbb`, `incomplete_lbbb`, `ivcd`
- **ConductionDefect.fascicular** — `none`, `lafb`, `lpfb`
- **EctopyModel.pattern** — `random`, `bigeminy`, `trigeminy`, `quadrigeminy`, `couplet`, `nsvt`
- **Intervals.qtc_formula** — `bazett`, `fridericia`, `framingham`, `hodges`
- **Pacemaker.mode** — `none`, `VVI`, `AAI`, `DDD`, `BiV`
- **Patient.body_habitus** — `normal`, `thin`, `obese`, `pregnant`, `barrel_chest`
- **Patient.electrode_placement_error** — `none`, `la_ra_swap`, `high_precordial`, `low_precordial`, `ll_ra_swap`, `v1v2_high`
- **Patient.sex** — `male`, `female`, `unspecified`
- **STTLesion.evolution** — `hyperacute`, `acute`, `subacute`, `old`
- **STTLesion.kind** — `st_elevation`, `st_depression`, `t_inversion`, `hyperacute_t`, `flattening`, `wellens_a`, `wellens_b`, `de_winter`, `pericarditis`, `early_repolarisation`, `digitalis`, `strain`
- **accessory_pathway** — `left_lateral`, `left_posteroseptal`, `posteroseptal`, `right_anteroseptal`, `right_lateral`
- **artery** — `d1`, `lad`, `lcx`, `lmca`, `om`, `rca`, `wraparound_lad`
- **electrode** — `RA`, `LA`, `LL`, `RL`, `V1`, `V2`, `V3`, `V4`, `V5`, `V6`
- **montage** — `12lead`, `3lead`, `5lead`, `ems3`
- **rhythm** — `sinus`, `sinus_brady`, `sinus_tach`, `fib`, `flutter`, `atrial_tach`, `multifocal_atrial`, `junctional`, `accelerated_junctional`, `svt`, `avnrt`, `avrt`, `vtach`, `ventricular_tachycardia`, `vfib`, `idioventricular`, `avr`, `asystole`, `paced_a`, `paced_v`, `paced_dual`
- **scenario** — `afib_controlled`, `afib_rvr`, `anterior_stemi`, `asystole_with_cpr`, `bifascicular`, `brugada`, `complete_heart_block`, `de_winter`, `flutter_2to1`, `hyperkalemia`, `hypokalemia`, `hypothermia`, `inferior_stemi`, `lateral_stemi`, `lbbb`, `lvh_strain`, `mobitz_ii`, `neonate_normal`, `normal`, `nstemi`, `nsvt`, `paced_vvi`, `pediatric_normal`, `pericarditis`, `posterior_mi`, `pvc_bigeminy`, `rbbb`, `svt`, `torsades`, `vfib`, `vt_monomorphic`, `wellens`, `wenckebach`, `wpw`
- **st_shape** — `concave`, `convex`, `downsloping`, `horizontal`, `sagging`, `tombstone`, `upsloping`
- **territory** — `anterior`, `anterolateral`, `anteroseptal`, `apical`, `global`, `high_lateral`, `inferior`, `inferobasal`, `inferolateral`, `inferoseptal`, `lateral`, `pericardial`, `posterior`, `right_ventricle`, `rv_outflow`, `septal`, `subendocardial`
- **ventricular_site** — `epicardial_lv`, `lv_anterior`, `lv_apex`, `lv_basal`, `lv_lateral`, `lv_posterior`, `lv_septal`, `rv_apex`, `rv_free_wall`, `rv_inflow`, `rv_outflow`

