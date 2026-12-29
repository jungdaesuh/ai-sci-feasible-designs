"""Challenge baseline targets displayed with the active problem profile."""

# Baseline targets from the challenge (ALM-NGOpt scores).
BASELINE_TARGETS: dict[str, float] = {
    "p1": 2.10,  # max_elongation (minimize) — beat means < 2.10
    "p2": 8.61,  # lgradB (maximize) — beat means > 8.61
    "p3": 0.0,  # multi-objective HV — no single scalar target
}
