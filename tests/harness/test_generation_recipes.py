"""Exercise the executable rotating-ellipse recipes through the real sandbox."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from harness.sandbox import execute_sandboxed

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
RECIPE_DOCUMENTS = (
    REPOSITORY_ROOT / "strategies/library/generation/rotating_ellipse_compact.md",
    REPOSITORY_ROOT / "strategies/library/generation/rotating_ellipse_low_aspect.md",
)
PYTHON_FENCE = re.compile(r"```python[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)
SANDBOX_IMPORTS = """\
import json
from pathlib import Path
from constellaration.geometry.surface_rz_fourier import SurfaceRZFourier
"""
SANDBOX_VALIDATION = """\
boundary_json = Path("candidate_0.json").read_text(encoding="utf-8")
boundary = json.loads(boundary_json)
assert isinstance(boundary["r_cos"], list)
assert isinstance(boundary["z_sin"], list)
assert all(isinstance(row, list) for row in boundary["r_cos"])
assert all(isinstance(row, list) for row in boundary["z_sin"])
restored = SurfaceRZFourier.model_validate(boundary)
assert boundary["n_field_periods"] == expected_n_field_periods
assert restored.n_field_periods == expected_n_field_periods
assert restored.model_dump(mode="json") == boundary
"""


def _first_python_recipe(document_path: Path) -> str:
    document = document_path.read_text(encoding="utf-8")
    code_blocks = PYTHON_FENCE.findall(document)
    assert code_blocks, f"{document_path.name} has no Python recipe fence"
    return code_blocks[0]


def _configured_field_periods(recipe: str) -> int:
    module = ast.parse(recipe)
    generator_calls = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "generate_rotating_ellipse"
    ]
    assert len(generator_calls) == 1, "recipe must call the ellipse generator once"

    field_period_arguments = [
        keyword.value
        for keyword in generator_calls[0].keywords
        if keyword.arg == "n_field_periods"
    ]
    assert len(field_period_arguments) == 1, "recipe must specify n_field_periods"
    field_periods = ast.literal_eval(field_period_arguments[0])
    assert isinstance(field_periods, int), "n_field_periods must be an integer literal"
    return field_periods


@pytest.mark.parametrize(
    "document_path", RECIPE_DOCUMENTS, ids=("compact", "low-aspect")
)
@pytest.mark.parametrize(
    "assigned_field_periods",
    (3, 4),
    ids=("documented-nfp3", "assigned-nfp4"),
)
@pytest.mark.usefixtures("real_constellaration")
def test_documented_rotating_ellipse_recipe_emits_json_candidate(
    document_path: Path, assigned_field_periods: int, tmp_path: Path
) -> None:
    recipe = _first_python_recipe(document_path)
    documented_field_periods = _configured_field_periods(recipe)
    assert documented_field_periods == 3, (
        "recipes retain their documented NFP 3 default"
    )
    if assigned_field_periods != documented_field_periods:
        documented_argument = f"n_field_periods={documented_field_periods}"
        assert recipe.count(documented_argument) == 1
        recipe = recipe.replace(
            documented_argument,
            f"n_field_periods={assigned_field_periods}",
            1,
        )
    field_periods = _configured_field_periods(recipe)
    assert field_periods == assigned_field_periods
    source = "\n".join(
        (
            SANDBOX_IMPORTS,
            recipe,
            f"expected_n_field_periods = {field_periods}",
            SANDBOX_VALIDATION,
        )
    )

    result = execute_sandboxed(
        source, parents_dir=tmp_path, timeout=60, max_candidates=1
    )

    assert len(result.candidates) == 1, "recipe must emit exactly one candidate"
    assert result.candidates[0].metadata["source_file"] == "candidate_0.json"
