"""Valid proposal script that writes 3 candidate boundary JSONs.

Used by sandbox tests to verify correct candidate collection.
Uses only allowed imports (json, pathlib).
"""

import json
from pathlib import Path

staging_dir = Path(".")

# Three minimal boundary candidates with distinguishable coefficients.
for i in range(3):
    filename = f"candidate_{i}.json"
    boundary = {
        "r_cos": [[1.0 + 0.01 * i, 0.0, 0.0], [0.0, 0.05, 0.0]],
        "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.1 + 0.01 * i, 0.0]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
    (staging_dir / filename).write_text(json.dumps(boundary))
