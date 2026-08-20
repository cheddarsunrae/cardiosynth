"""
cardiosynth -- physiologically-modelled synthetic ECG generation.

    import cardiosynth as cs

    ecg = cs.simulate("sinus", rate=72, age=61, sex="male",
                      lesions=[cs.STTLesion(kind="st_elevation",
                                            territory="inferior",
                                            culprit_artery="rca",
                                            magnitude_mv=0.30)],
                      defect=cs.ConductionDefect(bundle_branch="rbbb"),
                      motion=0.4)
    cs.plot(ecg, path="strip.png")
    print(ecg.measurements())

The library models a moving cardiac dipole in three dimensions and projects it
onto lead vectors, so pathologies compose by vector addition rather than by
enumerating cases.
"""
from .api import SCENARIOS, scenario, simulate
from .conduction import (Activation, AVNodeModel, ConductionEngine,
                         EctopyModel, RhythmSpec, SinusModel)
from .config import (AcquisitionSpec, ArtifactSpec, ConductionDefect,
                     Electrolytes, Hypertrophy, Intervals, Pacemaker, Patient,
                     Preexcitation, STTLesion)
from .dataset import (generate_dataset, to_csv, to_wfdb,
                      write_annotations)
from .demographics import normal_values, qt_from_qtc, qtc_from_qt
from .geometry import TERRITORY, lead_vectors, territory_vector
from .help import SCENARIO_NOTES, describe, help, options
from .morphology import VENTRICULAR_SITES
from .render import plot, plot_rhythm_strip
from .synth import ECG, MONTAGES, ECGSynthesizer

__version__ = "0.1.0"

__all__ = [
    "simulate", "scenario", "SCENARIOS",
    "ECG", "ECGSynthesizer", "MONTAGES",
    "Patient", "Intervals", "ConductionDefect", "STTLesion", "Electrolytes",
    "Hypertrophy", "Preexcitation", "Pacemaker", "ArtifactSpec",
    "AcquisitionSpec",
    "RhythmSpec", "AVNodeModel", "SinusModel", "EctopyModel",
    "ConductionEngine", "Activation",
    "TERRITORY", "territory_vector", "lead_vectors", "VENTRICULAR_SITES",
    "normal_values", "qt_from_qtc", "qtc_from_qt",
    "help", "options", "describe", "SCENARIO_NOTES",
    "plot", "plot_rhythm_strip",
    "generate_dataset", "to_csv", "to_wfdb", "write_annotations",
    "__version__",
]
