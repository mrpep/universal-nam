"""Real-time-oriented DSP & Wave Digital Filter (WDF) circuit models for nam3."""

from nam3.dsp.effects import (
    AnalogTapeDelay,
    CabinetIR,
    Chorus,
    PlateReverb,
    load_cabinet_ir_folder,
    synthesize_cabinet_ir,
)
from nam3.dsp.pedalboard import Pedalboard
from nam3.dsp.wdf import (
    Capacitor,
    CryBabyWah,
    DiodePair,
    Inductor,
    ParallelAdaptor,
    ResistiveVoltageSource,
    Resistor,
    SeriesAdaptor,
    WDFFuzzFace,
    WDFOverdrive,
    wright_omega,
)

__all__ = [
    "AnalogTapeDelay",
    "CabinetIR",
    "Capacitor",
    "Chorus",
    "CryBabyWah",
    "DiodePair",
    "Inductor",
    "ParallelAdaptor",
    "Pedalboard",
    "PlateReverb",
    "ResistiveVoltageSource",
    "Resistor",
    "SeriesAdaptor",
    "WDFFuzzFace",
    "WDFOverdrive",
    "synthesize_cabinet_ir",
    "wright_omega",
]
