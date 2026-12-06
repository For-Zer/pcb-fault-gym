"""pcb_fault_gym: Stealth fault injection and multi-solution grading gym for JLCEDA .eprj3.

Importing the package registers the **whole** fault library, not just the first three.  The covert
batch lives in its own module (:mod:`pcb_fault_gym.faults_covert`) and registers itself through the
same ``register_fault`` hook the base library uses, so nothing else — builder, grader, CLI — needs to
know the library grew.  Loading it here rather than at a call site makes the registry complete
whenever the package is imported, so ``list_faults()``, the CLI table and an exam paper built from an
id string all see the same 12 classes.

The import is guarded: if a downstream user installs the package without the covert module (an
unlikely but legal packaging choice), the base three faults still work instead of the whole import
failing.
"""

from __future__ import annotations

__version__ = "0.1.0"

_BASE_FAULTS = ("TimingResistorTamper", "PolarityReversal", "HiddenNodeSplit")

try:  # pragma: no cover - the fallback only triggers in a stripped install
    from . import faults_covert as _faults_covert  # noqa: F401 - registers faults 4-12
except ImportError:  # pragma: no cover
    _faults_covert = None
