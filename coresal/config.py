"""Single-experiment switches. Select them before importing the model."""

import hashlib
import os

SIDE = 352
BATCH = 16
EPOCHS = 150
PVT_SHA = "d91bbdd26068cbabcadb3e10db5fd04ee56028fc431da5d2fd5e92c2207de300"
TRAIN = {"ORSSD": 600, "EORSSD": 1400, "ORSI-4199": 2000}
WEIGHTS = {"A": 0.50, "B": 0.0, "C": 0.10, "R0": 0.10, "R1": 0.10, "R2": 0.10}
CONTROLS = ("I00", "I10", "I01", "I-D", "I-G", "I-E", "I16", "I-V", "I-P", "I-L", "I-Q")
# The internal flags preserve the branch conditions of the frozen training code.
VARIANT = os.getenv("CORESAL_VARIANT", "C")
if VARIANT not in (*WEIGHTS, *CONTROLS):
    raise ValueError(f"Unknown experiment {VARIANT}")
GROUP = {
    "C": "F",
    "A": "F",
    "B": "T3",
    "R0": "T0",
    "R1": "T1",
    "R2": "T2",
    "I-V": "IV",
    "I-P": "IP",
}.get(VARIANT, VARIANT)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
