"""Static analysis, OS confinement, and proposal result validation."""

from __future__ import annotations

import errno
import json
import textwrap
from pathlib import Path

import pytest

from harness import sandbox as sandbox_mod
from harness.sandbox import (
    ALLOWED_IMPORTS,
    FORBIDDEN_CALLS,
    FORBIDDEN_IMPORT_PREFIXES,
    FORBIDDEN_MODULES,
    FORBIDDEN_NAMES,
    MAX_FILE_SIZE,
    STDERR_CAPTURE_BYTES,
    STDOUT_TAIL_BYTES,
    SandboxEscapeError,
    SandboxExecutionError,
    SandboxStaticViolation,
    SandboxTimeoutError,
    describe_sandbox_policy,
    execute_sandboxed,
    validate_static,
)
from harness.types import CandidateBundle

_FIXTURES = Path(__file__).parent / "fixtures"
_WRITE_DENIED = rf"\[Errno ({errno.EPERM}|{errno.EACCES}|{errno.EROFS})\]"


class TestDescribeSandboxPolicy:
    def test_describes_executable_policy_constants(self):
        summary = describe_sandbox_policy()
        for allowed_import in ALLOWED_IMPORTS:
            assert allowed_import in summary
        for forbidden in FORBIDDEN_CALLS | FORBIDDEN_NAMES:
            assert forbidden in summary
        for forbidden in FORBIDDEN_MODULES | FORBIDDEN_IMPORT_PREFIXES:
            assert forbidden in summary
        assert "Persistent filesystem writes" in summary


def _require_constellaration_geometry_stack() -> None:
    pytest.importorskip(
        "constellaration.geometry.surface_rz_fourier",
        reason="requires constellaration geometry package in test environment",
    )
    # A package mock can supply arbitrary attributes in the parent process,
    # but a fresh sandbox interpreter needs the actual submodule.
    pytest.importorskip(
        "vmecpp._pydantic_numpy",
        reason="requires vmecpp _pydantic_numpy extension",
    )


# ---------------------------------------------------------------------------
# Layer 1: Static Analysis (AST-based)
# ---------------------------------------------------------------------------


class TestValidateStatic:
    def test_static_rejects_os_import(self):
        """import os is detected as a forbidden pattern."""
        source = "import os\nos.system('echo hi')"
        violations = validate_static(source)
        assert len(violations) >= 1
        assert any("import" in v and "os" in v for v in violations)

    def test_static_rejects_from_os_import(self):
        source = "from os import path"
        violations = validate_static(source)
        assert len(violations) >= 1

    def test_static_rejects_eval(self):
        """eval() is detected as a forbidden pattern."""
        source = "x = eval('1+1')"
        violations = validate_static(source)
        assert len(violations) >= 1
        assert any("eval" in v for v in violations)

    def test_static_rejects_exec(self):
        source = "exec('print(1)')"
        violations = validate_static(source)
        assert len(violations) >= 1

    def test_static_rejects_subprocess(self):
        source = "import subprocess\nsubprocess.run(['ls'])"
        violations = validate_static(source)
        assert len(violations) >= 1

    def test_static_rejects_sqlite3(self):
        source = "import sqlite3\nconn = sqlite3.connect('db.sqlite')"
        violations = validate_static(source)
        assert len(violations) >= 1

    def test_static_rejects_dunder_import(self):
        source = "m = __import__('os')"
        violations = validate_static(source)
        assert len(violations) >= 1

    def test_static_allows_numpy(self):
        """numpy is in the allowed imports and passes static analysis."""
        source = "import numpy as np\nx = np.array([1, 2, 3])"
        violations = validate_static(source)
        assert violations == []

    def test_static_allows_json(self):
        source = "import json\ndata = json.dumps({'key': 'val'})"
        violations = validate_static(source)
        assert violations == []

    def test_static_allows_pathlib(self):
        source = "from pathlib import Path\np = Path('.')"
        violations = validate_static(source)
        assert violations == []

    def test_static_allows_scipy(self):
        """scipy and scipy.optimize are in allowed imports."""
        source = "import scipy\nfrom scipy.optimize import minimize"
        violations = validate_static(source)
        assert violations == []

    def test_static_rejects_constellaration_forward_model(self):
        """Proposal sandbox keeps VMEC evaluation in workers."""
        for source in (
            "from constellaration.forward_model import forward_model",
            "from constellaration import forward_model",
            "import constellaration.forward_model as fm",
        ):
            violations = validate_static(source)
            assert len(violations) >= 1

    def test_static_ignores_comments(self):
        """Forbidden patterns inside comments are not flagged."""
        source = "# import os\n# eval('x')\nx = 1"
        violations = validate_static(source)
        assert violations == []

    def test_static_ignores_string_literals(self):
        """Forbidden patterns inside string literals are not flagged."""
        source = 'msg = "do not import os"\nprint(msg)'
        violations = validate_static(source)
        assert violations == []

    def test_static_multiple_violations(self):
        """Multiple forbidden patterns all reported."""
        source = "import os\nimport subprocess\neval('x')"
        violations = validate_static(source)
        assert len(violations) >= 3

    def test_static_syntax_error(self):
        """Syntax errors produce a violation."""
        source = "def foo(\n  invalid syntax here"
        violations = validate_static(source)
        assert len(violations) == 1
        assert "SyntaxError" in violations[0]

    def test_static_rejects_disallowed_import(self):
        """Imports not in ALLOWED_IMPORTS are rejected."""
        source = "import struct\nstruct.pack('i', 42)"
        violations = validate_static(source)
        assert len(violations) >= 1
        assert any("disallowed" in v for v in violations)

    def test_static_rejects_multiprocessing(self):
        """multiprocessing is not in allowed imports."""
        source = "import multiprocessing"
        violations = validate_static(source)
        assert len(violations) >= 1

    def test_static_allows_time(self):
        """time module is in allowed imports."""
        source = "import time\ntime.sleep(0.1)"
        violations = validate_static(source)
        assert violations == []

    def test_static_allows_datasets(self):
        """datasets is in allowed imports for import-time library access.

        Fetching dataset rows from inside ``run_python`` is a separate
        cache/proxy/slice decision outside the OS-sandbox migration.
        """
        source = (
            "from datasets import load_dataset\n"
            "ds = load_dataset('proxima-fusion/constellaration')"
        )
        violations = validate_static(source)
        assert violations == []

    def test_static_allows_constellaration_submodule(self):
        """constellaration submodules are allowed."""
        source = (
            "from constellaration.geometry.surface_rz_fourier import SurfaceRZFourier"
        )
        violations = validate_static(source)
        assert violations == []

    def test_static_allows_advertised_geometry_helpers(self):
        """Newly advertised geometry helpers pass static validation."""
        source = textwrap.dedent("""\
            from constellaration.initial_guess import (
                generate_nae,
                generate_rotating_ellipse,
            )
            from constellaration.geometry.surface_rz_fourier import (
                evaluate_minor_radius,
                get_largest_non_zero_modes,
                set_max_mode_numbers,
                spectral_width,
            )
            from scipy.optimize import minimize
        """)
        violations = validate_static(source)
        assert violations == []

    def test_static_rejects_constellaration_settings_name(self):
        """ConstellarationSettings remains worker-owned, not proposal-owned."""
        violations = validate_static("settings = ConstellarationSettings()\n")
        assert len(violations) >= 1
        assert any("ConstellarationSettings" in v for v in violations)

    def test_static_allows_proposal_helpers(self):
        """harness.proposal_helpers is the only allowed harness.* import."""
        source = textwrap.dedent("""\
            from harness.proposal_helpers import (
                load_parent, set_mode, scale_abs_n, blend, write_candidate,
            )
        """)
        violations = validate_static(source)
        assert violations == []

    def test_static_allows_narrow_value_error_probe_pattern(self):
        """LLM may wrap generate_nae in try/except ValueError to learn safe params."""
        source = textwrap.dedent("""\
            from constellaration.initial_guess import generate_nae
            for p in [{"aspect_ratio": 3.5}]:
                try:
                    surf = generate_nae(**p)
                except ValueError:
                    continue
        """)
        violations = validate_static(source)
        assert violations == []

    def test_static_rejects_other_harness_submodules(self):
        """harness root is NOT generally allowed; only proposal_helpers escapes."""
        for source in (
            "from harness.governor import GovernorConfig",
            "from harness.sandbox import execute_sandboxed",
            "from harness.state_reader import read_snapshot",
            "import harness",
        ):
            violations = validate_static(source)
            assert len(violations) >= 1, f"expected rejection for: {source!r}"


# ---------------------------------------------------------------------------
# _build_sandbox_env
# ---------------------------------------------------------------------------


class TestBuildSandboxEnv:
    def test_pythonpath_includes_constellaration_src(self, tmp_path):
        """PYTHONPATH includes constellaration/src and repo root."""
        from harness.sandbox import _build_sandbox_env

        env = _build_sandbox_env(tmp_path / "staging")
        pythonpath = env["PYTHONPATH"]
        assert "constellaration/src" in pythonpath
        parts = pythonpath.split(":")
        assert len(parts) >= 2

    def test_tmpdir_points_into_staging(self, tmp_path):
        """TMPDIR is confined to staging so stdlib tempfile cannot escape."""
        from harness.sandbox import _build_sandbox_env

        staging = tmp_path / "staging"
        env = _build_sandbox_env(staging)
        assert env["TMPDIR"] == str(staging)


# ---------------------------------------------------------------------------
# Layer 2 + 3: Execution + Post-exec Validation
# ---------------------------------------------------------------------------


class TestExecuteSandboxed:
    def test_execute_valid_script_produces_candidates(self, tmp_path):
        """Valid script produces CandidateBundle list."""
        source = (_FIXTURES / "valid_proposal.py").read_text()
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        bundles = execute_sandboxed(source, parents_dir, timeout=30).candidates

        assert len(bundles) == 3
        for b in bundles:
            assert isinstance(b, CandidateBundle)
            assert "r_cos" in b.boundary
            assert "z_sin" in b.boundary
            assert b.metadata["source_file"].startswith("candidate_")

    def test_execute_oversized_candidate_raises(self, tmp_path):
        """A candidate JSON exceeding MAX_FILE_SIZE raises SandboxEscapeError."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        source = textwrap.dedent(f"""\
            from pathlib import Path

            Path("candidate_0.json").write_text("x" * {MAX_FILE_SIZE + 1})
        """)

        with pytest.raises(SandboxEscapeError, match="exceeds"):
            execute_sandboxed(source, parents_dir, timeout=30)

    def test_execute_tool_based_script_produces_candidate(self, tmp_path):
        """A proposal may use an advertised tool and write candidate JSON."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        source = textwrap.dedent("""\
            import json
            import numpy as np
            from pathlib import Path

            from scipy.optimize import minimize

            def objective(x):
                return float((x[0] - 0.08) ** 2 + (x[1] - 0.12) ** 2)

            result = minimize(objective, np.array([0.05, 0.10]))
            r_delta = float(result.x[0])
            z_delta = float(result.x[1])

            output = {
                "r_cos": [[0.0, 1.0, 0.0], [0.0, r_delta, 0.0]],
                "z_sin": [[0.0, 0.0, 0.0], [0.0, z_delta, 0.0]],
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }
            Path("candidate_0.json").write_text(json.dumps(output))
        """)

        bundles = execute_sandboxed(source, parents_dir, timeout=30).candidates

        assert len(bundles) == 1
        assert bundles[0].boundary["n_field_periods"] == 3
        assert len(bundles[0].boundary["r_cos"]) == 2
        assert len(bundles[0].boundary["r_cos"][0]) == 3

    def test_execute_geometry_tool_based_script_produces_candidate(self, tmp_path):
        """A proposal may use advertised geometry helpers and write JSON."""
        _require_constellaration_geometry_stack()
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        source = textwrap.dedent("""\
            import json
            from pathlib import Path

            from constellaration.geometry.surface_rz_fourier import (
                evaluate_minor_radius,
                set_max_mode_numbers,
                spectral_width,
            )
            from constellaration.initial_guess import generate_rotating_ellipse

            surface = generate_rotating_ellipse(
                aspect_ratio=8.0,
                elongation=1.8,
                rotational_transform=0.45,
                n_field_periods=3,
            )
            expanded = set_max_mode_numbers(surface, 2, 2)
            radius = float(evaluate_minor_radius(expanded, n_theta=8, n_phi=9))
            width = float(spectral_width([expanded.r_cos, expanded.z_sin]))
            boundary = expanded.model_dump(mode="json")
            boundary["r_cos"][1][2] += 1.0e-6 * radius
            boundary["z_sin"][1][2] += 1.0e-6 * width
            Path("candidate_0.json").write_text(json.dumps(boundary))
        """)

        bundles = execute_sandboxed(source, parents_dir, timeout=30).candidates

        assert len(bundles) == 1
        assert bundles[0].boundary["n_field_periods"] == 3
        assert len(bundles[0].boundary["r_cos"]) == 3
        assert len(bundles[0].boundary["r_cos"][0]) == 5

    def test_execute_timeout_raises(self, tmp_path):
        """Infinite-loop script raises SandboxTimeoutError within timeout + margin."""
        source = (_FIXTURES / "timeout_proposal.py").read_text()
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        with pytest.raises(SandboxTimeoutError):
            execute_sandboxed(source, parents_dir, timeout=2)

    def test_execute_static_violation_raises(self, tmp_path):
        """Script with forbidden imports raises SandboxStaticViolation."""
        source = (_FIXTURES / "adversarial_proposal.py").read_text()
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        with pytest.raises(SandboxStaticViolation) as exc_info:
            execute_sandboxed(source, parents_dir, timeout=10)
        assert len(exc_info.value.violations) >= 2

    def test_execute_with_parent_files(self, tmp_path):
        """Parent boundary files are accessible inside the sandbox."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()
        parent_boundary = {
            "r_cos": [[1.0, 0.0, 0.0], [0.0, 0.05, 0.0]],
            "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
        }
        (parents_dir / "parent_1.json").write_text(json.dumps(parent_boundary))

        source = """
import json
from pathlib import Path

staging = Path(".")
parents = Path("parents")

parent = json.loads((parents / "parent_1.json").read_text())
parent["n_field_periods"] = 3
parent["is_stellarator_symmetric"] = True

(staging / "candidate_0.json").write_text(json.dumps(parent))
"""
        bundles = execute_sandboxed(source, parents_dir, timeout=30).candidates

        assert len(bundles) == 1
        assert "r_cos" in bundles[0].boundary

    def test_execute_numpy_script_produces_candidates(self, tmp_path):
        """Script using numpy runs successfully (transitive os import allowed)."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        source = textwrap.dedent("""\
            import json
            import numpy as np
            from pathlib import Path

            np.random.seed(42)
            r_cos = np.random.randn(2, 3).tolist()
            z_sin = np.random.randn(2, 3).tolist()
            boundary = {
                "r_cos": r_cos,
                "z_sin": z_sin,
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }
            Path("candidate_0.json").write_text(json.dumps(boundary))
        """)
        bundles = execute_sandboxed(source, parents_dir, timeout=30).candidates

        assert len(bundles) == 1
        assert "r_cos" in bundles[0].boundary

    def test_execute_empty_output(self, tmp_path):
        """Script that produces no files returns empty list."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()
        source = "x = 1 + 1\n"

        bundles = execute_sandboxed(source, parents_dir, timeout=10).candidates

        assert bundles == []

    def test_execute_nonzero_exit_raises(self, tmp_path):
        """Script that exits with error raises SandboxExecutionError."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()
        source = "raise RuntimeError('boom')\n"

        with pytest.raises(SandboxExecutionError, match="boom"):
            execute_sandboxed(source, parents_dir, timeout=10)


# ---------------------------------------------------------------------------
# Static rejection, timeouts and filesystem confinement
# ---------------------------------------------------------------------------


class TestGate1Safety:
    def test_adversarial_fixture_blocked(self, tmp_path):
        """adversarial_proposal.py is blocked by static analysis."""
        source = (_FIXTURES / "adversarial_proposal.py").read_text()
        violations = validate_static(source)
        assert len(violations) >= 2  # os import + eval at minimum

    def test_timeout_fixture_terminates(self, tmp_path):
        """timeout_proposal.py terminates within timeout limit."""
        source = (_FIXTURES / "timeout_proposal.py").read_text()
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        with pytest.raises(SandboxTimeoutError):
            execute_sandboxed(source, parents_dir, timeout=2)

    @pytest.mark.parametrize("relative_dir", ["..", "../.."])
    def test_post_exec_path_traversal_caught(self, tmp_path, monkeypatch, relative_dir):
        """Both levels above staging belong to this test, even on failure."""
        monkeypatch.setattr(sandbox_mod.tempfile, "tempdir", str(tmp_path))
        source = textwrap.dedent(f"""\
            from pathlib import Path

            if Path.cwd().parent.parent != Path({str(tmp_path.resolve())!r}):
                raise RuntimeError("unexpected sandbox layout")
            (Path({relative_dir!r}) / "outside.json").write_text("changed")
        """)
        with pytest.raises(SandboxExecutionError, match=_WRITE_DENIED):
            execute_sandboxed(source, tmp_path / "parents", timeout=10)
        assert not (tmp_path / "outside.json").exists()

    def test_parents_modification_caught(self, tmp_path):
        """Modifying a parent file raises SandboxEscapeError."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()
        parent_boundary = {
            "r_cos": [[1.0, 0.0, 0.0], [0.0, 0.05, 0.0]],
            "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
        }
        (parents_dir / "parent.json").write_text(json.dumps(parent_boundary))

        # Script overwrites the parent file inside the sandbox.
        source = """
from pathlib import Path
(Path("parents") / "parent.json").write_text('{"tampered": true}')
"""
        with pytest.raises(SandboxEscapeError, match="tampered"):
            execute_sandboxed(source, parents_dir, timeout=10)

    def test_static_rejects_builtins_access(self):
        """Accessing __builtins__ is blocked by static analysis."""
        source = "imp = __builtins__.__dict__['__import__']\nos = imp('os')"
        violations = validate_static(source)
        assert len(violations) >= 1
        assert any("__builtins__" in v for v in violations)

    @pytest.mark.parametrize(
        "operation",
        [
            'target.write_text("changed")',
            'with open(target, "w") as f: f.write("changed")',
            "target.touch()",
            "target.mkdir()",
        ],
        ids=["write", "open", "touch", "mkdir"],
    )
    def test_runtime_blocks_creation_outside_staging(self, tmp_path, operation):
        target = tmp_path / "outside"
        source = (
            f"from pathlib import Path\ntarget = Path({str(target)!r})\n{operation}"
        )
        with pytest.raises(SandboxExecutionError, match=_WRITE_DENIED):
            execute_sandboxed(source, tmp_path / "parents", timeout=10)
        assert not target.exists()

    def test_runtime_blocks_path_rename_escape(self, tmp_path):
        target = tmp_path / "outside.json"
        source = textwrap.dedent(f"""\
            from pathlib import Path

            Path("temp.json").touch()
            Path("temp.json").rename({str(target)!r})
        """)
        # Moving between the writable and read-only mounts may return EXDEV.
        denial = _WRITE_DENIED + rf"|\[Errno {errno.EXDEV}\]"
        with pytest.raises(SandboxExecutionError, match=denial):
            execute_sandboxed(source, tmp_path / "parents", timeout=10)
        assert not target.exists()

    @pytest.mark.parametrize("operation", ['open(target, "r+")', "target.unlink()"])
    def test_runtime_blocks_file_changes_outside_staging(self, tmp_path, operation):
        target = tmp_path / "outside.txt"
        target.write_text("unchanged")
        source = (
            f"from pathlib import Path\ntarget = Path({str(target)!r})\n{operation}"
        )
        with pytest.raises(SandboxExecutionError, match=_WRITE_DENIED):
            execute_sandboxed(source, tmp_path / "parents", timeout=10)
        assert target.read_text() == "unchanged"

    def test_runtime_blocks_path_rmdir_outside(self, tmp_path):
        target = tmp_path / "outside"
        target.mkdir()
        source = f"from pathlib import Path\nPath({str(target)!r}).rmdir()"
        with pytest.raises(SandboxExecutionError, match=_WRITE_DENIED):
            execute_sandboxed(source, tmp_path / "parents", timeout=10)
        assert target.is_dir()

    def test_static_blocks_pathlib_os_attribute(self):
        """pathlib.os.system() is blocked by static analysis (.os attribute)."""
        source = "import pathlib\npathlib.os.system('echo pwned')\n"
        violations = validate_static(source)
        assert len(violations) >= 1
        assert any(".os" in v for v in violations)

    def test_static_blocks_pathlib_os_makedirs(self):
        """pathlib.os.makedirs() is blocked by static analysis."""
        source = "import pathlib\npathlib.os.makedirs('subdir', exist_ok=True)\n"
        violations = validate_static(source)
        assert len(violations) >= 1

    def test_static_blocks_dict_subscript_escape(self):
        """pathlib.__dict__['os'] is blocked by static analysis (__dict__ attribute)."""
        source = 'import pathlib\npathlib.__dict__["os"].makedirs("subdir")\n'
        violations = validate_static(source)
        assert len(violations) >= 1
        assert any("__dict__" in v for v in violations)

    def test_static_blocks_getattribute_escape(self):
        """object.__getattribute__() is blocked by static analysis."""
        source = 'object.__getattribute__(None, "os")\n'
        violations = validate_static(source)
        assert len(violations) >= 1
        assert any("__getattribute__" in v for v in violations)

    def test_static_blocks_subclasses_escape(self):
        """Static analysis blocks class hierarchy traversal via __subclasses__."""
        source = "().__class__.__bases__[0].__subclasses__()\n"
        violations = validate_static(source)
        assert len(violations) >= 1
        assert any("__subclasses__" in v for v in violations)

    def test_static_blocks_globals_attribute(self):
        """f.__globals__ is blocked by static analysis."""
        source = 'f.__globals__["os"]\n'
        violations = validate_static(source)
        assert len(violations) >= 1
        assert any("__globals__" in v for v in violations)

    def test_runtime_allows_path_mkdir_inside_staging(self, tmp_path):
        """Path.mkdir() inside staging succeeds (not a false positive)."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        source = textwrap.dedent("""\
            from pathlib import Path
            Path("subdir").mkdir(exist_ok=True)
        """)
        bundles = execute_sandboxed(source, parents_dir, timeout=10).candidates
        assert bundles == []  # no candidates, but no error

    def test_max_candidates_cap(self, tmp_path):
        """Exceeding max_candidates raises SandboxEscapeError."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        source = """
import json
for i in range(10):
    b = {
        "r_cos": [[1.0 + 0.001 * i, 0.0, 0.0], [0.0, 0.05, 0.0]],
        "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
    with open(f"candidate_{i}.json", "w") as f:
        json.dump(b, f)
"""
        with pytest.raises(SandboxEscapeError, match="exceeding cap"):
            execute_sandboxed(source, parents_dir, timeout=10, max_candidates=5)

    def test_candidate_cap_ignores_non_candidate_json(self, tmp_path):
        """Only candidate_<n>.json files count as promoted boundaries."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        source = """
import json
b = {
    "r_cos": [[1.0, 0.0, 0.0], [0.0, 0.05, 0.0]],
    "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}
with open("candidate_0.json", "w") as f:
    json.dump(b, f)
with open("notes.json", "w") as f:
    json.dump({"ignored": True}, f)
"""
        bundles = execute_sandboxed(source, parents_dir, timeout=10, max_candidates=1)
        assert len(bundles.candidates) == 1
        assert bundles.candidates[0].metadata["source_file"] == "candidate_0.json"

    def test_default_candidate_cap_uses_live_constant(self, tmp_path, monkeypatch):
        """Default cap must late-bind harness.sandbox.MAX_CANDIDATES.

        Python evaluates default arguments at function definition time; a
        signature default of ``max_candidates=MAX_CANDIDATES`` freezes the
        old value and can make the prompt advertise a live monkeypatched cap
        that sandbox enforcement ignores.
        """
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()
        monkeypatch.setattr(sandbox_mod, "MAX_CANDIDATES", 5)

        source = """
import json
for i in range(6):
    b = {
        "r_cos": [[1.0 + 0.001 * i, 0.0, 0.0], [0.0, 0.05, 0.0]],
        "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
        "n_field_periods": 3,
        "is_stellarator_symmetric": True,
    }
    with open(f"candidate_{i}.json", "w") as f:
        json.dump(b, f)
"""
        with pytest.raises(SandboxEscapeError, match="exceeding cap of 5"):
            execute_sandboxed(source, parents_dir, timeout=10)


# ---------------------------------------------------------------------------
# Strategy archive: strategies/*.md and per-candidate operator_family sidecars
# survive the ephemeral sandbox tempdir via SandboxResult.
# ---------------------------------------------------------------------------


class TestStrategyArchiveCollection:
    """Sandbox lifecycle preserves strategy artefacts for the promote sweep.

    The wrapper tempdir is destroyed when ``execute_sandboxed`` returns; any
    ``strategies/*.md`` or ``candidate_<n>.operator_family`` files the script
    wrote must be read into memory before that cleanup. These tests pin the
    contract that :class:`SandboxResult` carries them back.
    """

    def test_strategies_md_persisted_in_sandbox_result(self, tmp_path):
        """A script writing ``strategies/<any-stem>.md`` populates
        ``strategy_files`` with the contents under the CANONICAL content-
        SHA filename — the harness re-keys the agent-chosen stem so the
        agent never has to predict the SHA before writing.
        """
        from harness.promote import compute_strategy_sha

        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        body = "---\nsummary: rotating ellipse seed\nparents: []\n---\n# rationale\n"
        canonical_sha = compute_strategy_sha(body)
        source = textwrap.dedent(f"""\
            import json
            from pathlib import Path

            Path("strategies").mkdir()
            Path("strategies/my_idea.md").write_text(
                {body!r}
            )

            boundary = {{
                "r_cos": [[1.0, 0.0, 0.0], [0.0, 0.05, 0.0]],
                "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }}
            Path("candidate_0.json").write_text(json.dumps(boundary))
        """)
        result = execute_sandboxed(source, parents_dir, timeout=10)

        assert len(result.candidates) == 1
        assert len(result.strategy_files) == 1
        name, content = result.strategy_files[0]
        # Re-keyed: filename is canonical SHA, not the agent's stem.
        assert name == f"{canonical_sha}.md"
        assert "rotating ellipse seed" in content
        assert "# rationale" in content

    def test_strategies_empty_when_no_strategies_dir(self, tmp_path):
        """A vanilla script that writes only candidates returns an empty
        ``strategy_files`` list (the dir is never created)."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        source = textwrap.dedent("""\
            import json
            from pathlib import Path

            boundary = {
                "r_cos": [[1.0, 0.0, 0.0], [0.0, 0.05, 0.0]],
                "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }
            Path("candidate_0.json").write_text(json.dumps(boundary))
        """)
        result = execute_sandboxed(source, parents_dir, timeout=10)

        assert result.strategy_files == []
        assert result.operator_family_assignments == {}

    def test_operator_family_sidecar_captured(self, tmp_path):
        """A sidecar ``candidate_<n>.operator_family`` is captured into
        ``SandboxResult.operator_family_assignments`` keyed by the candidate
        filename so the post-sandbox layer can re-emit it next to the
        re-indexed candidate.

        Bare-SHA sidecar values (no matching local ``.md`` written this
        cycle) pass through untouched — the agent is allowed to attribute
        new candidates to an already-archived strategy.
        """
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        source = textwrap.dedent("""\
            import json
            from pathlib import Path

            boundary = {
                "r_cos": [[1.0, 0.0, 0.0], [0.0, 0.05, 0.0]],
                "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }
            Path("candidate_0.json").write_text(json.dumps(boundary))
            Path("candidate_0.operator_family").write_text("7a2f3b1c9d4e\\n")

            boundary2 = {
                "r_cos": [[1.0, 0.0, 0.0], [0.0, 0.06, 0.0]],
                "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.11, 0.0]],
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }
            Path("candidate_1.json").write_text(json.dumps(boundary2))
        """)
        result = execute_sandboxed(source, parents_dir, timeout=10)

        assert len(result.candidates) == 2
        # Only the first candidate had a sidecar; the second is untagged.
        assert result.operator_family_assignments == {
            "candidate_0.json": "7a2f3b1c9d4e",
        }

    def test_agent_stem_in_sidecar_rekeyed_to_canonical_sha(self, tmp_path):
        """The agent writes ``strategies/my_idea.md`` AND a
        sidecar containing the stem ``my_idea``. The harness re-keys
        the strategy file to ``<sha>.md`` AND rewrites the sidecar
        value to the same canonical SHA, so the persisted
        ``operator_family`` matches the strategy row's primary key.
        """
        from harness.promote import compute_strategy_sha

        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        body = '---\nsummary: "agent stem round-trip"\nparents: []\n---\n# rationale\n'
        canonical_sha = compute_strategy_sha(body)
        source = textwrap.dedent(f"""\
            import json
            from pathlib import Path

            Path("strategies").mkdir()
            Path("strategies/my_idea.md").write_text({body!r})

            boundary = {{
                "r_cos": [[1.0, 0.0, 0.0], [0.0, 0.05, 0.0]],
                "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }}
            Path("candidate_0.json").write_text(json.dumps(boundary))
            Path("candidate_0.operator_family").write_text("my_idea\\n")
        """)
        result = execute_sandboxed(source, parents_dir, timeout=10)

        # Strategy file re-keyed.
        assert [name for name, _ in result.strategy_files] == [f"{canonical_sha}.md"]
        # Sidecar rewritten from stem to canonical SHA.
        assert result.operator_family_assignments == {
            "candidate_0.json": canonical_sha,
        }


# ---------------------------------------------------------------------------
# stdout capture: the script's stdout is surfaced back through SandboxResult,
# tail-capped at STDOUT_TAIL_BYTES so the agent can read its own experiment
# output.
# ---------------------------------------------------------------------------


class TestStdoutCapture:
    def test_stdout_roundtrips_into_result(self, tmp_path):
        """A script's print output is captured in ``SandboxResult.stdout_tail``."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        source = 'print("HELLO_FROM_SANDBOX")\n'
        result = execute_sandboxed(source, parents_dir, timeout=10)

        assert "HELLO_FROM_SANDBOX" in result.stdout_tail

    def test_stdout_tail_truncated_with_marker(self, tmp_path):
        """Output larger than the cap is head-truncated with a marker."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        source = f'print("A" * {STDOUT_TAIL_BYTES + 5000})\n'
        result = execute_sandboxed(source, parents_dir, timeout=10)

        assert result.stdout_tail.startswith("...[stdout head truncated]...")
        assert "A" in result.stdout_tail
        assert len(result.stdout_tail.encode()) <= STDOUT_TAIL_BYTES + 64

    def test_stdout_empty_string_when_no_output(self, tmp_path):
        """A script that prints nothing yields an empty stdout tail."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        result = execute_sandboxed("x = 1 + 1\n", parents_dir, timeout=10)

        assert result.stdout_tail == ""


class TestStderrCapture:
    """Failure-path stderr must keep BOTH ends of the capture.

    Python tracebacks put the crash location (``Traceback`` frames, the
    agent's own script line) at the head and the ``ExceptionType: message``
    on the final line. Long array values in a message can push the exception
    type and all frames out of a tail-only capture.
    """

    def test_huge_exception_message_keeps_traceback_and_type(self, tmp_path):
        """Both the crash location and the exception label survive capping.

        The sentinel is built in a statement PRIOR to the raise so it cannot
        appear in the traceback's echoed source line (which lands in the
        head); "TAIL_SENTINEL" in the message therefore proves the tail
        survived, and "raise TypeError(msg)" proves the head (frames)
        survived. Either half dropped alone fails this test.
        """
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()
        source = 'msg = "F" * 40000 + "TAIL_SENTINEL"\nraise TypeError(msg)\n'

        with pytest.raises(SandboxExecutionError) as excinfo:
            execute_sandboxed(source, parents_dir, timeout=10)

        message = str(excinfo.value)
        assert "Traceback" in message  # head (frames) survived
        assert "_proposal.py" in message  # crash location survived
        assert "raise TypeError(msg)" in message  # head-only: echoed source
        assert "TAIL_SENTINEL" in message  # tail-only: end of the message
        assert "stderr bytes elided" in message  # elision is explicit
        # Character bound is the true invariant (decode never yields more
        # chars than input bytes); re-encoded UTF-8 bytes can exceed the cap
        # for invalid input (U+FFFD is 3 bytes), so do not assert on bytes.
        assert len(message) <= STDERR_CAPTURE_BYTES + 256

    def test_bounded_stderr_passthrough_under_cap(self):
        """Captures at or under the cap are returned whole, no marker."""
        raw = b"Traceback (most recent call last):\nTypeError: boom\n"

        out = sandbox_mod._bounded_stderr(raw)

        assert out == raw.decode()
        assert "elided" not in out

    def test_bounded_stderr_keeps_head_and_tail_over_cap(self):
        """Oversized captures keep both ends and name the elided byte count."""
        head = b"HEAD_SENTINEL_" + b"h" * (STDERR_CAPTURE_BYTES // 2)
        tail = b"t" * (STDERR_CAPTURE_BYTES // 2) + b"_TAIL_SENTINEL"
        raw = head + b"m" * 10_000 + tail

        out = sandbox_mod._bounded_stderr(raw)

        assert out.startswith("HEAD_SENTINEL_")
        assert out.endswith("_TAIL_SENTINEL")
        elided = len(raw) - 2 * (STDERR_CAPTURE_BYTES // 2)
        assert f"...[{elided} stderr bytes elided]...\n" in out
        assert len(out) <= STDERR_CAPTURE_BYTES + 64


# ---------------------------------------------------------------------------
# Scientific libraries run under the OS sandbox with caches in staging.
# ---------------------------------------------------------------------------


class TestScientificStackIntegration:
    @pytest.mark.slow
    def test_scientific_stack_runs_under_real_sandbox(self, tmp_path):
        """nevergrad/sklearn/jax/numba import and run inside the sandbox.

        Each library prints a marker only reachable after its computation
        succeeds; asserting the markers proves the
        imports actually executed, not merely that no exception surfaced.
        """
        for lib in ("nevergrad", "sklearn", "jax", "numba"):
            pytest.importorskip(lib, reason=f"requires {lib} in test environment")

        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()

        source = textwrap.dedent("""\
            import json
            from pathlib import Path

            import numpy as np
            import nevergrad as ng
            import jax.numpy as jnp
            import numba
            from sklearn.linear_model import LinearRegression

            optimizer = ng.optimizers.NGOpt(parametrization=1, budget=5)
            for _ in range(5):
                cand = optimizer.ask()
                loss = float((cand.value[0] - 3.0) ** 2)
                optimizer.tell(cand, loss)
            best = float(optimizer.provide_recommendation().value[0])
            print(f"NGOPT_BEST={best}")

            X = np.array([[0.0], [1.0], [2.0], [3.0]])
            y = np.array([1.0, 3.0, 5.0, 7.0])
            coef = float(LinearRegression().fit(X, y).coef_[0])
            print(f"SKLEARN_COEF={coef}")

            print(f"JAX_SUM={float(jnp.array([1.0, 2.0]).sum())}")

            @numba.njit
            def _add(a, b):
                return a + b

            print(f"NUMBA_RESULT={_add(2, 3)}")

            boundary = {
                "r_cos": [[1.0, 0.0, 0.0], [0.0, 0.05, 0.0]],
                "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
                "n_field_periods": 3,
                "is_stellarator_symmetric": True,
            }
            Path("candidate_0.json").write_text(json.dumps(boundary))
        """)

        result = execute_sandboxed(source, parents_dir, timeout=120)

        assert len(result.candidates) == 1
        assert "NGOPT_BEST=" in result.stdout_tail
        assert "SKLEARN_COEF=" in result.stdout_tail
        assert "JAX_SUM=3.0" in result.stdout_tail
        assert "NUMBA_RESULT=5" in result.stdout_tail


# ---------------------------------------------------------------------------
# Persistent workspace: contents of ``workspace_dir`` are copied into
# ``staging/workspace/`` pre-exec and back out post-exec on success, so the
# agent's helpers/surrogates/data survive across run_python calls and cycles.
# ---------------------------------------------------------------------------


class TestWorkspacePersistence:
    def test_workspace_copy_in_and_out_roundtrip(self, tmp_path):
        """A pre-seeded workspace file is readable; a new one is copied back."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()
        workspace_dir = tmp_path / "workspace"
        workspace_dir.mkdir()
        (workspace_dir / "seed.txt").write_text("SEEDED")

        source = textwrap.dedent("""\
            from pathlib import Path
            print(f"READ={Path('workspace/seed.txt').read_text()}")
            Path("workspace/new.txt").write_text("FROM_SCRIPT")
        """)
        result = execute_sandboxed(
            source, parents_dir, timeout=10, workspace_dir=workspace_dir
        )

        assert "READ=SEEDED" in result.stdout_tail
        # Original persisted; new file copied back into the persistent dir.
        assert (workspace_dir / "seed.txt").read_text() == "SEEDED"
        assert (workspace_dir / "new.txt").read_text() == "FROM_SCRIPT"

    def test_workspace_persists_across_two_calls(self, tmp_path):
        """A file written in one call is readable in a separate later call."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()
        workspace_dir = tmp_path / "workspace"
        workspace_dir.mkdir()

        execute_sandboxed(
            "from pathlib import Path\n"
            'Path("workspace/state.txt").write_text("PERSISTED")\n',
            parents_dir,
            timeout=10,
            workspace_dir=workspace_dir,
        )
        result = execute_sandboxed(
            "from pathlib import Path\n"
            "print(f\"GOT={Path('workspace/state.txt').read_text()}\")\n",
            parents_dir,
            timeout=10,
            workspace_dir=workspace_dir,
        )

        assert "GOT=PERSISTED" in result.stdout_tail

    def test_workspace_over_cap_raises(self, tmp_path, monkeypatch):
        """A workspace exceeding the size cap raises before copy-back."""
        monkeypatch.setattr(sandbox_mod, "WORKSPACE_SIZE_CAP_BYTES", 16)
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()
        workspace_dir = tmp_path / "workspace"
        workspace_dir.mkdir()

        source = textwrap.dedent("""\
            from pathlib import Path
            Path("workspace/big.txt").write_text("x" * 1000)
        """)
        with pytest.raises(sandbox_mod.SandboxWorkspaceTooLargeError):
            execute_sandboxed(
                source, parents_dir, timeout=10, workspace_dir=workspace_dir
            )

    def test_workspace_dir_absent_is_tolerated(self, tmp_path):
        """A not-yet-created workspace dir on the first call is not an error."""
        parents_dir = tmp_path / "parents"
        parents_dir.mkdir()
        workspace_dir = tmp_path / "workspace"  # deliberately not created

        result = execute_sandboxed(
            'from pathlib import Path\nPath("workspace").mkdir(exist_ok=True)\n'
            'Path("workspace/first.txt").write_text("HELLO")\n',
            parents_dir,
            timeout=10,
            workspace_dir=workspace_dir,
        )

        assert result.stdout_tail == ""
        # Copy-back creates the persistent dir from the script's output.
        assert (workspace_dir / "first.txt").read_text() == "HELLO"
