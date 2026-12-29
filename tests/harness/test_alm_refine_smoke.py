import os
import time
import json
import sqlite3
import pytest
from unittest import mock
import numpy as np
from concurrent import futures

from harness.alm_refine import refine_with_alm_ngopt
from harness.tools import ToolContext
from ai_scientist.memory.repository import hash_payload

# Env gates. The module is skipped entirely only when NEITHER live gate is
# set; individual tests carry their own per-test ``skipif`` so each live test
# requires its specific env var (and so a normal ``pytest`` run skips both).
_LIVE_SMOKE = os.environ.get("RUN_LIVE_VMEC_SMOKE") == "1"
_LIVE_PROCESS_SMOKE = os.environ.get("RUN_LIVE_VMEC_PROCESS_SMOKE") == "1"

pytestmark = pytest.mark.skipif(
    not (_LIVE_SMOKE or _LIVE_PROCESS_SMOKE),
    reason="Only runs when RUN_LIVE_VMEC_SMOKE=1 or RUN_LIVE_VMEC_PROCESS_SMOKE=1 is set",
)

# Known terminal reasons returned by refine_with_alm_ngopt.
_KNOWN_STOPPED_REASONS = {"maxit", "stalled", "feasible"}


DUMMY_PARAMS = {
    "r_cos": [
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.1, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    "z_sin": [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -0.1, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    "n_field_periods": 3,
    "is_stellarator_symmetric": True,
}


# Tests whose (original) name is in this set opt OUT of the
# ProcessPoolExecutor->ThreadPoolExecutor patch so they exercise the REAL
# multiprocessing path. Keyed by name (not a custom marker) to avoid
# registering a marker in pyproject.toml, which is out of edit scope here.
_REAL_PROCESS_POOL_TESTS = {"test_real_process_pool_smoke"}


def _to_jsonable(obj):
    """``json.dumps`` default for numpy arrays/scalars in a model_dump()."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"not JSON-serializable: {type(obj)!r}")


@pytest.fixture(autouse=True)
def mock_multiprocessing_executor(request):
    # Use ThreadPoolExecutor to make process-spawning synchronous and preserve
    # mock patches. The real-process-pool smoke test opts out so the REAL
    # ProcessPoolExecutor + forkserver + pickle path executes (the whole point
    # of test_real_process_pool_smoke).
    if request.node.originalname in _REAL_PROCESS_POOL_TESTS:
        yield
        return
    with mock.patch(
        "concurrent.futures.ProcessPoolExecutor", futures.ThreadPoolExecutor
    ):
        yield


@pytest.fixture
def smoke_ctx(tmp_path):
    db_path = tmp_path / "smoke_harness.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT,
            config_json TEXT,
            git_sha TEXT,
            constellaration_sha TEXT,
            notes TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id INTEGER,
            problem TEXT,
            params_json TEXT,
            seed INTEGER,
            status TEXT,
            design_hash TEXT,
            operator_family TEXT DEFAULT '',
            model_route TEXT DEFAULT ''
        )
        """
    )
    conn.execute(
        """
        INSERT INTO experiments (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-01-01T00:00:00+00:00', '{}', 'test_sha', 'const_sha', NULL)
        """
    )

    sha = hash_payload(DUMMY_PARAMS)
    conn.execute(
        """
        INSERT INTO candidates (experiment_id, problem, params_json, seed, status, design_hash)
        VALUES (1, 'p1', ?, 1, 'pending', ?)
        """,
        (json.dumps(DUMMY_PARAMS), sha),
    )
    conn.commit()
    conn.close()

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()

    return ToolContext(
        run_dir=run_dir,
        staging_dir=staging_dir,
        db_path=db_path,
    )


@pytest.fixture
def vmec_evaluable_sha(smoke_ctx):
    """Seed a real VMEC-evaluable boundary into the smoke DB and return its sha.

    ``DUMMY_PARAMS`` does NOT survive a real VMEC evaluation (the initial
    forward-model call raises ``ToolError("initial boundary fails VMEC
    evaluation")`` before the optimization loop is reached). The documented
    cold-start "rotating ellipse" config (P1 uses nfp=3) evaluates cleanly in
    ~1.5s, so both live smoke tests seed it as their starting boundary.

    The harness reads the candidate's ``params_json`` back via
    ``SurfaceRZFourier.model_validate``, so we store a JSON-clean dict and key
    the DB row by ``hash_payload`` of that dict.
    """
    from constellaration import initial_guess

    ellipse = initial_guess.generate_rotating_ellipse(
        aspect_ratio=6.0,
        elongation=3.0,
        rotational_transform=0.9,
        n_field_periods=3,
    )
    boundary_params = json.loads(json.dumps(ellipse.model_dump(), default=_to_jsonable))
    sha = hash_payload(boundary_params)

    conn = sqlite3.connect(str(smoke_ctx.db_path))
    conn.execute(
        """
        INSERT INTO candidates (experiment_id, problem, params_json, seed, status, design_hash)
        VALUES (1, 'p1', ?, 2, 'pending', ?)
        """,
        (json.dumps(boundary_params), sha),
    )
    conn.commit()
    conn.close()
    return sha


@pytest.mark.skipif(
    not _LIVE_SMOKE, reason="Only runs when RUN_LIVE_VMEC_SMOKE=1 is set"
)
def test_live_vmec_smoke_run(smoke_ctx, vmec_evaluable_sha):
    import nevergrad

    original_ngopt = nevergrad.optimizers.NGOpt

    # Wrap NGOpt to force a very small budget (2) for rapid smoke testing
    class SmallBudgetNGOpt(original_ngopt):
        def __init__(self, *args, **kwargs):
            kwargs["budget"] = 2
            super().__init__(*args, **kwargs)

    sha = vmec_evaluable_sha

    with mock.patch("nevergrad.optimizers.NGOpt", SmallBudgetNGOpt):
        result = refine_with_alm_ngopt(
            boundary_sha=sha,
            ctx=smoke_ctx,
            # refine -> bounds_initial=0.05 keeps perturbed candidates VMEC-fast
            # (~7-8s); scout's bounds_initial=0.3 can make a single eval run 10+
            # minutes. budget is forced to 2 by SmallBudgetNGOpt regardless.
            mode="refine",
            feasibility_target="minimize_objective",
            num_workers=1,
        )

        # Shape / contract of the returned dict. ``total_inner_evals`` is NOT
        # asserted to an exact value: ``rest_budget`` derives from the per-mode
        # budget (a ramped scheme that is independent of the NGOpt-constructor
        # budget forced by SmallBudgetNGOpt), so the true count is data- and
        # budget-scheme-dependent and would be brittle to pin down.
        assert result["input_sha"] == sha
        assert isinstance(result["refined_sha"], str) and result["refined_sha"]
        assert result["stopped_reason"] in _KNOWN_STOPPED_REASONS
        assert result["total_inner_evals"] >= 1
        assert result["vmec_failure_count"] <= result["total_inner_evals"]
        # The refined candidate should be canonicalized and written to staging.
        assert len(smoke_ctx.candidates_written) > 0
        assert smoke_ctx.candidates_written[0].exists()


@pytest.mark.skipif(
    not _LIVE_PROCESS_SMOKE,
    reason="Only runs when RUN_LIVE_VMEC_PROCESS_SMOKE=1 is set",
)
def test_real_process_pool_smoke(smoke_ctx, vmec_evaluable_sha):
    """De-risk the REAL multiprocessing path used in production.

    Unlike ``test_live_vmec_smoke_run`` (and every test in
    ``test_alm_refine.py``), this test does NOT mock
    ``concurrent.futures.ProcessPoolExecutor`` -> ``ThreadPoolExecutor``.
    Its name is in ``_REAL_PROCESS_POOL_TESTS`` so the autouse fixture skips
    its patch, and ``refine_with_alm_ngopt`` runs exactly as in production:

      * real ``concurrent.futures.ProcessPoolExecutor``
      * with ``multiprocessing.get_context("forkserver")``
      * pickling the submitted args to subprocesses
        (``runner.objective_constraints``, jax arrays, the
        ``GeometricalProblem``, and ``unravel_and_unmask_fn`` from
        ``pytree.mask_and_ravel``)
      * JAX evaluating inside freshly-spawned forkserver workers.

    The thing being proven is that this path executes end-to-end without
    raising (no "can't pickle ..." error, no JAX-fork crash) and that at
    least one real VMEC evaluation completed in a subprocess.

    Uses ``num_workers=2`` so the pool genuinely runs >1 concurrent
    forkserver worker (args pickled to multiple subprocesses), and a tiny
    NGOpt budget (2) so the run finishes in a few VMEC evaluations.

    NOTE: ``DUMMY_PARAMS`` (used by ``test_live_vmec_smoke_run``) does NOT
    survive a real VMEC evaluation -- it makes the initial forward-model call
    raise ``ToolError("initial boundary fails VMEC evaluation")`` before the
    process pool is ever reached, so it cannot exercise this path. Instead we
    seed the documented cold-start "rotating ellipse" config, which VMEC
    evaluates cleanly, then refine that.

    NOTE on ``mode="refine"`` (not ``"scout"``): the per-evaluation VMEC cost
    is dominated by the *trust-region perturbation magnitude*, not the worker
    count. ``scout`` uses ``bounds_initial=0.3``; perturbed candidates that far
    from the seed are frequently VMEC-pathological and a single one can run
    10+ minutes. ``refine`` uses ``bounds_initial=0.05``, where perturbed
    candidates converge in ~7-8s, keeping this smoke test to a couple minutes.
    (This slowness is real operational intel for live runs: in scout mode a
    single iteration's wall time is gated by the slowest candidate in the
    batch, which can be very large.)
    """
    import nevergrad

    original_ngopt = nevergrad.optimizers.NGOpt

    class SmallBudgetNGOpt(original_ngopt):
        def __init__(self, *args, **kwargs):
            kwargs["budget"] = 2
            super().__init__(*args, **kwargs)

    # Real, VMEC-evaluable boundary (rotating ellipse, nfp=3) seeded into the
    # smoke DB by the ``vmec_evaluable_sha`` fixture (shared with
    # ``test_live_vmec_smoke_run``).
    sha = vmec_evaluable_sha

    t0 = time.time()
    with mock.patch("nevergrad.optimizers.NGOpt", SmallBudgetNGOpt):
        result = refine_with_alm_ngopt(
            boundary_sha=sha,
            ctx=smoke_ctx,
            # refine -> bounds_initial=0.05 (fast VMEC); budget forced to 2 by
            # SmallBudgetNGOpt so each of the maxit iterations submits 2 jobs.
            mode="refine",
            feasibility_target="minimize_objective",
            num_workers=2,  # >1 -> real concurrent forkserver workers
        )
    elapsed = time.time() - t0

    # Surface the load-bearing numbers (run with `-s` to see them).
    print(
        "\n[real_process_pool] "
        f"total_inner_evals={result['total_inner_evals']} "
        f"vmec_failure_count={result['vmec_failure_count']} "
        f"stopped_reason={result['stopped_reason']!r} "
        f"elapsed_seconds={result['elapsed_seconds']:.1f} "
        f"wall_elapsed={elapsed:.1f}"
    )

    # Shape / contract of the returned dict.
    assert result["input_sha"] == sha
    assert isinstance(result["refined_sha"], str) and result["refined_sha"]
    assert result["stopped_reason"] in _KNOWN_STOPPED_REASONS

    # THE de-risk assertion: at least one VMEC evaluation actually ran inside
    # a forkserver subprocess via the real ProcessPoolExecutor. If pickling or
    # JAX-in-subprocess had failed, the run would either have raised before
    # returning, or every eval would have been swallowed as a VMEC failure.
    assert result["total_inner_evals"] >= 1
    assert result["vmec_failure_count"] < result["total_inner_evals"], (
        "every subprocess eval failed -> real ProcessPoolExecutor/forkserver/"
        "pickle path is broken (see worker stderr above)"
    )

    # A refined candidate was canonicalized and written to staging.
    assert len(smoke_ctx.candidates_written) > 0
    assert smoke_ctx.candidates_written[0].exists()
