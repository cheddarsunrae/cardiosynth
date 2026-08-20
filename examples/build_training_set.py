"""Generate a labelled training corpus with realistic prehospital artifact."""
import cardiosynth as cs

# weight toward the rhythms that actually matter for a field QA model
scenarios = ["normal", "afib_rvr", "afib_controlled", "flutter_2to1",
             "inferior_stemi", "anterior_stemi", "lateral_stemi",
             "posterior_mi", "nstemi", "vt_monomorphic", "vfib",
             "complete_heart_block", "wenckebach", "mobitz_ii",
             "pvc_bigeminy", "nsvt", "svt", "lbbb", "rbbb", "hyperkalemia",
             "paced_vvi", "asystole_with_cpr"]
weights = [22, 8, 6, 3, 5, 5, 3, 3, 6, 3, 2, 2, 3, 2, 5, 3, 3, 4, 4, 2, 3, 2]

index = cs.generate_dataset(
    2000, "training_set", scenarios=scenarios, weights=weights,
    duration=10, fs=500, artifact_severity=1.3, fmt="wfdb", seed=42)
print("index written to", index)
