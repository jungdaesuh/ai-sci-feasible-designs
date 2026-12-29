---
summary: "rotating ellipse seed with requested aspect_ratio=4.5"
parents: []
kind: "library"
---
# Rationale

This recipe calls ConStellaration's rotating-ellipse generator with an
aspect-ratio argument of 4.5, elongation 1.8, rotational-transform argument
0.42, and three field periods. These are generation inputs; the recipe does
not measure equilibrium or constraint metrics.

## When to use this

* As a generated seed in experiments that call for these parameter values.
* To compare a lower requested aspect-ratio value with the
  `rotating_ellipse_low_aspect.md` seed.

## Generation recipe

```python
from constellaration.initial_guess import generate_rotating_ellipse
from harness.proposal_helpers import write_candidate

surface = generate_rotating_ellipse(
    aspect_ratio=4.5,
    elongation=1.8,
    rotational_transform=0.42,
    n_field_periods=3,
)
write_candidate("candidate_0.json", surface.model_dump(mode="json"))
```

JSON-mode serialization converts the model's coefficient arrays to lists for
the existing candidate writer. This example uses three field periods. Set
`n_field_periods` to the assigned leaf's value before generation when it
differs; do not relabel the emitted coefficients afterward.

## Scope

This recipe generates and writes a boundary only. It does not run VMEC++,
establish equilibrium convergence or physical validity, verify feasibility,
or establish an edge rotational transform. Evaluate the emitted candidate
separately before making those claims.

## Sister entries

* `generation/rotating_ellipse_low_aspect.md` — generator arguments
  `aspect_ratio=6.0` and `elongation=1.5`.
