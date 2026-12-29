"""3-layer sandbox for LLM-generated proposal scripts.

Layer 1: Static analysis — reject forbidden imports/builtins before execution.
Layer 2: OS-native confinement — Seatbelt (macOS) or bwrap (Linux) kernel-
         enforced filesystem + network policy. Replaces the previous in-process
         monkey-patch wrapper.
Layer 3: Post-execution validation — verify no escapes touched the parents
         directory or the wrapper tree, validate candidate JSONs.

Stellarator-symmetry canonicalisation is centralised in :mod:`harness.canonicalize`
and applied by the ``write_candidate`` tool (see :mod:`harness.tools`). User
scripts that call ``SurfaceRZFourier.model_validate`` directly on a non-canonical
boundary will raise a validation error.

Internal deps: harness.types.CandidateBundle, harness.sandbox_os
External deps: subprocess, tempfile, ast, hashlib
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ai_scientist import p3_enqueue
from harness.promote import compute_strategy_sha
from harness.proposal_helpers import (
    read_candidate_parent_hashes,
    read_loaded_design_parent_hashes,
)
from harness.sandbox_os import (
    SandboxOSError,
    UnsupportedSandboxPlatform,
    is_darwin,
    is_linux,
    run_under_sandbox,
)
from harness.sandbox_policy.bwrap_args import describe_bwrap_policy
from harness.types import (
    CandidateBundle,
    collect_candidate_json_files,
    collect_strategy_files,
    read_operator_family_sidecar,
)


@dataclass(frozen=True)
class SandboxResult:
    """Outputs of one sandboxed proposal execution.

    ``candidates`` carry the sanitized boundary in memory.

    ``strategy_files`` is a list of ``(filename, markdown_content)`` pairs
    captured from ``staging/strategies/*.md`` before the ephemeral wrapper
    tempdir is destroyed. The caller (``harness.tools._run_python``) is
    responsible for materialising them into the cycle's persistent staging
    dir so :mod:`harness.promote` can later sweep them into the archive.

    ``operator_family_assignments`` maps each candidate's source filename
    (e.g. ``"candidate_0.json"``) to the contents of its sibling
    ``candidate_0.operator_family`` sidecar — typically a 12-char strategy
    SHA prefix. The map only contains entries for candidates whose sidecar
    was actually present; absent sidecar = untagged candidate.

    ``stdout_tail`` is the script's captured stdout, tail-capped at
    ``STDOUT_TAIL_BYTES`` (empty string when the script printed nothing).

    ``candidate_rejections`` retains each invalid output's admission error
    when qualification or a field-period domain is enabled.
    """

    candidates: list[CandidateBundle]
    strategy_files: list[tuple[str, str]]
    operator_family_assignments: dict[str, str]
    stdout_tail: str
    candidate_rejections: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Layer 1: Static Analysis (AST-based, fast pre-check)
# ---------------------------------------------------------------------------

FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "subprocess",
        "shutil",
        "socket",
        "urllib",
        "requests",
        "importlib",
        "sqlite3",
        "ctypes",
        "multiprocessing",
        "signal",
        "code",
        "pty",
        "pickle",
        "webbrowser",
        "http",
        "ftplib",
        "smtplib",
        "xmlrpc",
    }
)

FORBIDDEN_IMPORT_PREFIXES: frozenset[str] = frozenset(
    {
        "constellaration.forward_model",
    }
)

FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "globals",
        "locals",
        "compile",
    }
)

# Names whose access (ast.Name or ast.Attribute) indicates evasion attempts.
# Covers reflective access vectors: module dicts, class hierarchy traversal,
# function internals, and low-level attribute access.
FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__loader__",
        "__spec__",
        "__dict__",
        "__getattribute__",
        "__subclasses__",
        "__globals__",
        "__code__",
        "forward_model",
        "ConstellarationSettings",
    }
)

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "numpy",
        "json",
        "math",
        "copy",
        "pathlib",
        "itertools",
        "dataclasses",
        "typing",
        "time",
        "random",
        "functools",
        "collections",
        "constellaration",
        "constellaration.geometry",
        "constellaration.geometry.surface_rz_fourier",
        "constellaration.initial_guess",
        "scipy",
        "scipy.optimize",
        "datasets",
        "nevergrad",
        "cma",
        "jax",
        "simsopt",
        "pandas",
        "sklearn",
        "numba",
        "sympy",
        "joblib",
        "matplotlib",
        "harness.proposal_helpers",
    }
)

# Root modules derived from ALLOWED_IMPORTS for fast membership check.
# `harness` is intentionally excluded so that only the explicitly-allowed
# `harness.proposal_helpers` survives — not `harness.governor`, etc.
_ALLOWED_ROOTS: frozenset[str] = frozenset(
    m.split(".")[0] for m in ALLOWED_IMPORTS if not m.startswith("harness.")
)


def _symbol_set(names: str) -> frozenset[str]:
    """Read an immutable list of whitespace-separated policy symbols."""
    return frozenset(names.split())


# Qualified trials admit generic arithmetic and approved parent I/O. Exact
# import members matter here: libraries can also load files or pretrained data.
_QUALIFIED_MODULE_MEMBERS = {
    "math": frozenset(name for name in dir(math) if not name.startswith("_")),
    "copy": frozenset({"copy", "deepcopy"}),
    "functools": frozenset({"partial", "reduce"}),
    "itertools": _symbol_set("chain combinations permutations product"),
    "random": _symbol_set("Random choice gauss random seed uniform"),
    "numpy": _symbol_set(
        "abs all any arange array asarray average clip concatenate cos dot exp "
        "eye float64 full inf isfinite linspace log max mean median min pi "
        "random linalg meshgrid ones outer percentile reshape roll sign sin sort "
        "sqrt stack std sum tan transpose where zeros zeros_like"
    ),
    "numpy.linalg": _symbol_set("eig eigh lstsq norm pinv solve svd"),
    "numpy.random": frozenset({"default_rng"}),
    "scipy.optimize": frozenset({"least_squares", "minimize", "minimize_scalar"}),
    "harness.proposal_helpers": _symbol_set(
        "blend get_mode load_design_parent scale_abs_n set_mode write_candidate "
        "write_strategy"
    ),
}
_QUALIFIED_BUILTINS = _symbol_set(
    "Exception ValueError abs all any bool dict enumerate filter float int "
    "isinstance len list map max min print range reversed round set slice sorted "
    "str sum tuple zip"
)
_QUALIFIED_OBJECT_MEMBERS = _symbol_set(
    "T all any append astype clip copy extend flatten gauss get integers items "
    "keys lower max mean min normal pop random reshape shape sort std strip sum "
    "tolist uniform update values"
)

# Max candidate files a single script may produce. This is a sandbox abuse
# guard, not the eval-queue backpressure mechanism: lowering it changes
# single-lineage behavior and still does not bound k x turns generation under
# parallel lineages. Cross-lineage flood control lives in the promotion layer's
# per-lineage cap.
MAX_CANDIDATES: int = 128
# Max size per candidate JSON file (1 MB).
MAX_FILE_SIZE: int = 1_048_576
# Tail-cap for captured stdout surfaced back to the agent. Measured in
# bytes (not characters) so the payload into the model context stays
# bounded regardless of multi-byte content.
STDOUT_TAIL_BYTES: int = 32 * 1024
# Cap for failure-path stderr. Unlike stdout (tail-only: the latest prints
# matter most), stderr keeps BOTH ends: Python puts the traceback frames
# (WHERE the script crashed) at the head and ``ExceptionType: message`` on
# the final line, so either end alone can lose the diagnosis. A long array in an
# exception can otherwise crowd the exception type out of the captured tail.
STDERR_CAPTURE_BYTES: int = 32 * 1024
# Ceiling on the persistent agent workspace copied back out of staging after
# a successful run. Guards RUN_DIR against unbounded growth from accumulated
# helpers/surrogates/data tables the agent writes across cycles.
WORKSPACE_SIZE_CAP_BYTES: int = 64 * 1024 * 1024


def describe_sandbox_policy(*, qualified_design_inputs: bool = False) -> str:
    """Render sandbox policy facts from the executable policy constants."""
    forbidden_constructs = FORBIDDEN_CALLS | FORBIDDEN_NAMES
    forbidden_imports = FORBIDDEN_MODULES | FORBIDDEN_IMPORT_PREFIXES
    if is_darwin():
        os_layer = "macOS Seatbelt (sandbox-exec, closed-by-default)"
    elif is_linux():
        os_layer = describe_bwrap_policy()
    else:
        os_layer = "<unsupported platform — OS sandbox unavailable>"
    imports = _QUALIFIED_MODULE_MEMBERS if qualified_design_inputs else ALLOWED_IMPORTS
    return (
        f"Allowed imports: {_format_prompt_list(imports)}.\n"
        f"Forbidden calls/names: {_format_prompt_list(forbidden_constructs)}.\n"
        f"Forbidden imports/modules: {_format_prompt_list(forbidden_imports)}.\n"
        f"OS-native confinement: {os_layer}. Persistent filesystem writes are kernel-"
        "blocked outside the per-cycle staging dir; outbound network is denied."
    )


def _format_prompt_list(items: Iterable[str]) -> str:
    return ", ".join(sorted(items))


def validate_static(source: str, *, qualified_design_inputs: bool = False) -> list[str]:
    """Return list of violation descriptions (empty = pass).

    Uses AST-based analysis to avoid false positives on string
    literals and comments. Enforces both a forbidden-module blocklist
    and an allowed-module allowlist, plus forbidden name access.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]

    violations: list[str] = []

    for node in ast.walk(tree):
        # Check import statements against both blocklist and allowlist.
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_module = alias.name.split(".")[0]
                if _is_forbidden_import(alias.name):
                    violations.append(
                        f"line {node.lineno}: forbidden import '{alias.name}'"
                    )
                elif (
                    alias.name not in ALLOWED_IMPORTS
                    and root_module not in _ALLOWED_ROOTS
                ):
                    violations.append(
                        f"line {node.lineno}: disallowed import '{alias.name}'"
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None:
                root_module = node.module.split(".")[0]
                blocked_name = _forbidden_import_name_from_import_from(node)
                if blocked_name is not None:
                    violations.append(
                        f"line {node.lineno}: forbidden import 'from {blocked_name}'"
                    )
                elif (
                    node.module not in ALLOWED_IMPORTS
                    and root_module not in _ALLOWED_ROOTS
                ):
                    violations.append(
                        f"line {node.lineno}: disallowed import 'from {node.module}'"
                    )

        # Check forbidden function calls.
        elif isinstance(node, ast.Call):
            func_name = _extract_call_name(node)
            if func_name in FORBIDDEN_CALLS:
                violations.append(f"line {node.lineno}: forbidden call '{func_name}()'")

        # Check forbidden name access (evasion vectors like __builtins__).
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                violations.append(
                    f"line {node.lineno}: forbidden name access '{node.id}'"
                )
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_NAMES:
                violations.append(
                    f"line {node.lineno}: forbidden attribute access '.{node.attr}'"
                )
            # Block attribute access to forbidden module names.
            # Prevents transitive escape via e.g. pathlib.os.system().
            elif node.attr in FORBIDDEN_MODULES:
                violations.append(
                    f"line {node.lineno}: forbidden module attribute '.{node.attr}'"
                )

    if qualified_design_inputs:
        violations.extend(_qualified_source_violations(tree))
    return violations


def _qualified_module_access(name: str) -> bool:
    if name in _QUALIFIED_MODULE_MEMBERS:
        return True
    module, _, member = name.rpartition(".")
    return member in _QUALIFIED_MODULE_MEMBERS.get(module, ())


def _qualified_source_violations(tree: ast.Module) -> list[str]:
    """Restrict qualified proposal source to reviewed imports and data access."""
    violations: list[str] = []
    imports: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _QUALIFIED_MODULE_MEMBERS:
                    violations.append(
                        f"line {node.lineno}: unqualified import {alias.name}"
                    )
                imports[alias.asname or alias.name.split(".")[0]] = (
                    alias.name if alias.asname else alias.name.split(".")[0]
                )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = f"{node.module}.{alias.name}"
                if node.level or not _qualified_module_access(name):
                    violations.append(f"line {node.lineno}: unqualified import {name}")
                imports[alias.asname or alias.name] = name

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id.startswith("__") or (
                hasattr(builtins, node.id) and node.id not in _QUALIFIED_BUILTINS
            ):
                violations.append(f"line {node.lineno}: unqualified name {node.id}")
        elif isinstance(node, ast.Attribute):
            parts = []
            root = node
            while isinstance(root, ast.Attribute):
                parts.append(root.attr)
                root = root.value
            module = imports.get(root.id) if isinstance(root, ast.Name) else None
            if isinstance(node.ctx, ast.Load) and (
                _qualified_module_access(".".join((module, *reversed(parts))))
                if module
                else node.attr in _QUALIFIED_OBJECT_MEMBERS
            ):
                continue
            prefix = ".".join(reversed(parts))
            # The public module prefix is traversed only to reach a vetted member.
            if (
                isinstance(node.ctx, ast.Load)
                and module
                and any(
                    allowed.startswith(f"{module}.{prefix}.")
                    for allowed in _QUALIFIED_MODULE_MEMBERS
                )
            ):
                continue
            violations.append(f"line {node.lineno}: unqualified attribute {prefix}")

    return violations


def _is_forbidden_import(module_name: str) -> bool:
    root_module = module_name.split(".")[0]
    return root_module in FORBIDDEN_MODULES or any(
        module_name == prefix or module_name.startswith(f"{prefix}.")
        for prefix in FORBIDDEN_IMPORT_PREFIXES
    )


def _forbidden_import_name_from_import_from(node: ast.ImportFrom) -> str | None:
    if node.module is None:
        return None
    if _is_forbidden_import(node.module):
        return node.module
    for alias in node.names:
        qualified = f"{node.module}.{alias.name}"
        if _is_forbidden_import(qualified):
            return qualified
    return None


def _extract_call_name(node: ast.Call) -> str:
    """Extract the function name from a Call node."""
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


# ---------------------------------------------------------------------------
# Layer 2: OS-native confinement (Seatbelt / bwrap) + Execution
# ---------------------------------------------------------------------------


def _repo_root() -> Path:
    """Repo root (parent of the ``harness`` package)."""
    return Path(__file__).resolve().parents[1]


def _python_runtime_roots() -> list[Path]:
    """Readable filesystem roots required for the interpreter to run.

    Returns the venv root and the realpath'd Python install dir. uv-managed
    interpreters live outside the venv and reference their shared libraries
    via ``@executable_path/../lib`` — without that root in the readable
    set, dyld fails before user code starts.
    """
    interpreter = Path(sys.executable)
    real_interpreter = interpreter.resolve()
    # <install_root>/bin/python3.x -> install_root is two levels up.
    install_root = real_interpreter.parent.parent
    venv_root = interpreter.parent.parent.resolve()
    return [venv_root, install_root]


def _build_sandbox_env(staging_dir: Path) -> dict[str, str]:
    """Minimal environment for the OS-sandboxed subprocess.

    PYTHONPATH bootstraps ``constellaration.src`` and the repo root.
    TMPDIR is bound inside staging so stdlib ``tempfile`` writes stay
    within the writable region. VIRTUAL_ENV and a narrow PATH are passed
    through; nothing else from the host environment is exported.
    """
    repo = _repo_root()
    env: dict[str, str] = {
        "STAGING_DIR": str(staging_dir),
        "TMPDIR": str(staging_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "MPLCONFIGDIR": str(staging_dir / ".matplotlib"),
        "NUMBA_CACHE_DIR": str(staging_dir / ".numba"),
        "JAX_PLATFORMS": "cpu",
        "XDG_CACHE_HOME": str(staging_dir / ".cache"),
    }
    bootstrap = f"{repo / 'constellaration' / 'src'}:{repo}"
    existing = os.environ.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{bootstrap}:{existing}" if existing else bootstrap
    venv = os.environ.get("VIRTUAL_ENV")
    if venv is not None:
        env["VIRTUAL_ENV"] = venv
    env["PATH"] = f"{Path(sys.executable).parent}:/usr/bin:/bin"
    # Preserve HOME so libraries that look up ~ for runtime caches do not
    # crash on a missing variable. Writes to ~ are kernel-blocked anyway.
    home = os.environ.get("HOME")
    if home is not None:
        env["HOME"] = home
    return env


def _hash_file(path: Path) -> str:
    """Compute SHA-256 hash of a file's contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_dir(directory: Path) -> dict[str, str]:
    """Record {filename: sha256} for every file in directory."""
    return {f.name: _hash_file(f) for f in directory.iterdir() if f.is_file()}


def _tail_stdout(raw: bytes) -> str:
    """Tail-cap captured stdout to the last ``STDOUT_TAIL_BYTES`` bytes.

    Tail-only is right for stdout: the script's latest prints are the most
    relevant. Failure-path stderr keeps both ends instead — see
    :func:`_bounded_stderr`.
    """
    if len(raw) <= STDOUT_TAIL_BYTES:
        return raw.decode(errors="replace")
    return "...[stdout head truncated]...\n" + raw[-STDOUT_TAIL_BYTES:].decode(
        errors="replace"
    )


def _bounded_stderr(raw: bytes) -> str:
    """Bound failure-path stderr to ``STDERR_CAPTURE_BYTES``, keeping BOTH ends.

    The head holds the traceback frames (the line in the agent's script that
    crashed); the tail holds the ``ExceptionType: message`` final line.
    Oversized captures elide the middle with an explicit byte-count marker.

    The bound is on input bytes and therefore on output CHARACTERS (decode
    never yields more chars than bytes); re-encoded UTF-8 byte size can
    exceed the cap for invalid input (U+FFFD replacement is 3 bytes). The
    LLM-context budget is character/token-shaped, so chars are the invariant.
    """
    if len(raw) <= STDERR_CAPTURE_BYTES:
        return raw.decode(errors="replace")
    half = STDERR_CAPTURE_BYTES // 2
    elided = len(raw) - 2 * half
    return (
        raw[:half].decode(errors="replace")
        + f"\n...[{elided} stderr bytes elided]...\n"
        + raw[-half:].decode(errors="replace")
    )


def _persist_workspace(workspace_staging: Path, workspace_dir: Path) -> None:
    """Copy the sandboxed workspace back to its persistent home, size-capped.

    No-op when the script never materialised ``staging/workspace/`` (nothing to
    persist). Raises :class:`SandboxWorkspaceTooLargeError` before copying when
    the total exceeds ``WORKSPACE_SIZE_CAP_BYTES``.
    """
    if not workspace_staging.exists():
        return
    total = sum(p.stat().st_size for p in workspace_staging.rglob("*") if p.is_file())
    if total > WORKSPACE_SIZE_CAP_BYTES:
        raise SandboxWorkspaceTooLargeError(
            f"workspace is {total} bytes, exceeding cap of {WORKSPACE_SIZE_CAP_BYTES}"
        )
    shutil.copytree(workspace_staging, workspace_dir, dirs_exist_ok=True)


def execute_sandboxed(
    source: str,
    parents_dir: Path,
    timeout: int = 120,
    *,
    max_candidates: int | None = None,
    workspace_dir: Path | None = None,
    qualified_design_inputs: bool = False,
    allowed_field_periods: tuple[int, ...] | None = None,
    prioritize_candidate_index: bool = False,
) -> SandboxResult:
    """Execute a proposal script in an OS-sandboxed subprocess.

    Layer 1 rejects forbidden imports/builtins before exec. Layer 2
    runs ``python <user.py>`` under ``sandbox-exec`` (macOS) or ``bwrap``
    (Linux) so the kernel enforces:
      * writes confined to the per-call staging dir,
      * outbound network denied.
    Layer 3 verifies parents/ was not tampered with and validates the
    emitted candidate JSONs.

    ``workspace_dir`` is the agent's persistent, cross-cycle scratch space.
    When provided, its contents are copied into ``staging/workspace/`` before
    execution (so the script can read prior artifacts and write new ones inside
    the confined region) and copied back afterwards — but only on a successful
    validation, so a rejected run never persists a workspace.

    Raises:
        SandboxStaticViolation: If static analysis finds forbidden patterns.
        SandboxTimeoutError: If execution exceeds timeout.
        SandboxEscapeError: If post-exec validation detects escape attempts.
        SandboxExecutionError: If the script exits with a non-zero return code.
        SandboxWorkspaceTooLargeError: If the workspace to copy back exceeds
            ``WORKSPACE_SIZE_CAP_BYTES``.
        UnsupportedSandboxPlatform: If the host OS is not macOS or Linux.
        SandboxOSError: If the OS sandbox helper (sandbox-exec / bwrap)
            is unavailable.
    """
    candidate_cap = MAX_CANDIDATES if max_candidates is None else max_candidates

    violations = validate_static(
        source, qualified_design_inputs=qualified_design_inputs
    )
    if violations:
        raise SandboxStaticViolation(violations)

    # Two-level layout: wrapper/staging. The user script's cwd is the
    # staging dir. Anything outside staging is kernel-blocked.
    with tempfile.TemporaryDirectory(prefix="harness_sandbox_") as wrapper_dir:
        wrapper = Path(wrapper_dir)
        staging = wrapper / "staging"
        staging.mkdir()

        script_path = staging / "_proposal.py"
        script_path.write_text(source)

        # Copy parent boundaries into a subdirectory of staging.
        sandbox_parents = staging / "parents"
        sandbox_parents.mkdir()
        if parents_dir.is_dir():
            for f in parents_dir.iterdir():
                if f.suffix == ".json":
                    (sandbox_parents / f.name).write_bytes(f.read_bytes())

        # Snapshot parents before execution for integrity verification.
        parents_snapshot = _snapshot_dir(sandbox_parents)

        # Snapshot the entire wrapper tree to detect escape writes at any depth.
        pre_exec_files = _snapshot_tree(wrapper)

        # Inject the persistent workspace into staging AFTER the escape baseline
        # is taken, so the mental model stays "baseline first, then inject".
        # ``exists()`` guard: the dir may be absent on a fresh lineage's first
        # call (a test invoking this directly runs before the governor's mkdir).
        if (
            not qualified_design_inputs
            and workspace_dir is not None
            and workspace_dir.exists()
        ):
            shutil.copytree(workspace_dir, staging / "workspace", dirs_exist_ok=True)

        readable_roots = [_repo_root(), *_python_runtime_roots()]
        env = _build_sandbox_env(staging)

        try:
            result = run_under_sandbox(
                command=[sys.executable, str(script_path)],
                staging_dir=staging,
                readable_roots=readable_roots,
                cwd=staging,
                env=env,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxTimeoutError(f"Script exceeded {timeout}s timeout") from exc

        if result.returncode != 0:
            raise SandboxExecutionError(
                f"Script exited with code {result.returncode}: "
                f"{_bounded_stderr(result.stderr)}"
            )

        # Layer 3: Post-execution validation.
        collected = _collect_and_validate(
            staging,
            sandbox_parents,
            parents_snapshot,
            wrapper,
            pre_exec_files,
            candidate_cap,
            stdout_tail=_tail_stdout(result.stdout),
            qualified_design_inputs=qualified_design_inputs,
            allowed_field_periods=allowed_field_periods,
            prioritize_candidate_index=prioritize_candidate_index,
        )
        # Persist the (possibly script-modified) workspace back only after
        # validation succeeds — a raised tamper/escape/cap error means the run
        # is being rejected, so its workspace must not overwrite the last good
        # one.
        if not qualified_design_inputs and workspace_dir is not None:
            _persist_workspace(staging / "workspace", workspace_dir)
        return collected


# ---------------------------------------------------------------------------
# Layer 3: Post-Execution Validation
# ---------------------------------------------------------------------------


def _collect_and_validate(
    staging: Path,
    parents_dir: Path,
    parents_snapshot: dict[str, str],
    wrapper: Path,
    pre_exec_files: set[Path],
    max_candidates: int,
    *,
    stdout_tail: str,
    qualified_design_inputs: bool = False,
    allowed_field_periods: tuple[int, ...] | None = None,
    prioritize_candidate_index: bool = False,
) -> SandboxResult:
    """Walk staging dir, validate candidates, detect escapes.

    Strategy artefacts are re-keyed here so the agent does not need to
    predict the canonical content SHA before writing. The agent emits
    ``strategies/<any-stem>.md`` and ``candidate_<n>.operator_family``
    sidecars carrying the SAME stem; the sandbox computes the SHA from
    each markdown file's contents, returns the strategy file under its
    canonical ``<sha>.md`` name, and rewrites every matching sidecar
    value from the agent's chosen stem to the canonical SHA. Sidecars
    pointing at a stem with no matching ``.md`` are passed through
    untouched (legacy "bare SHA" usage stays supported, including the
    case where the agent references a SHA produced by an earlier cycle).
    """
    _verify_parents_untouched(parents_dir, parents_snapshot)
    _detect_escape_writes(wrapper, pre_exec_files, staging)

    # Reindexing in the caller preserves the collection order for promotion.
    json_files = collect_candidate_json_files(
        staging,
        by_index=(
            prioritize_candidate_index
            or qualified_design_inputs
            or allowed_field_periods is not None
        ),
    )
    if len(json_files) > max_candidates:
        raise SandboxEscapeError(
            f"Script produced {len(json_files)} files, "
            f"exceeding cap of {max_candidates}"
        )

    # Re-key strategy files: compute canonical SHA from contents and
    # build the agent-stem → canonical-SHA map for sidecar rewriting.
    strategy_files: list[tuple[str, str]] = []
    stem_to_sha: dict[str, str] = {}
    for md in collect_strategy_files(staging):
        _raise_if_too_large(md)
        md_text = md.read_text(encoding="utf-8")
        canonical_sha = compute_strategy_sha(md_text)
        strategy_files.append((f"{canonical_sha}.md", md_text))
        stem_to_sha[md.stem] = canonical_sha

    bundles: list[CandidateBundle] = []
    operator_family_assignments: dict[str, str] = {}
    candidate_rejections: dict[str, str] = {}
    loaded_parents = (
        read_loaded_design_parent_hashes(staging) if qualified_design_inputs else ()
    )
    sanitize = (
        p3_enqueue.sanitize_qualified_boundary
        if qualified_design_inputs
        else p3_enqueue.sanitize_candidate_boundary
    )
    for jf in json_files:
        resolved = jf.resolve()
        if not resolved.is_relative_to(staging.resolve()):
            raise SandboxEscapeError(
                f"Path traversal detected: {jf} resolves to {resolved}"
            )
        _raise_if_too_large(jf)
        sidecar_path = jf.with_suffix(".operator_family")
        if sidecar_path.is_file():
            _raise_if_too_large(sidecar_path)

        try:
            raw = json.loads(jf.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("candidate must be a boundary object")
            if allowed_field_periods is not None:
                p3_enqueue.validate_field_periods(raw, allowed_field_periods)
            boundary = sanitize(raw)
            parents = read_candidate_parent_hashes(jf)
            if qualified_design_inputs and (
                not parents or any(parent not in loaded_parents for parent in parents)
            ):
                raise ValueError(
                    "must declare design parents read by load_design_parent"
                )
        except (ValueError, RecursionError) as exc:
            if not qualified_design_inputs and allowed_field_periods is None:
                raise
            candidate_rejections[jf.name] = str(exc)
            continue
        bundles.append(
            CandidateBundle.of(
                boundary=boundary,
                metadata={"source_file": jf.name, "parent_design_hashes": parents},
            )
        )
        sidecar_value = read_operator_family_sidecar(jf)
        if sidecar_value:
            # Rewrite the agent's chosen stem (if any) to the canonical SHA.
            # Bare-SHA references (or stems naming no local md) pass through.
            operator_family_assignments[jf.name] = stem_to_sha.get(
                sidecar_value, sidecar_value
            )

    return SandboxResult(
        candidates=bundles,
        strategy_files=strategy_files,
        operator_family_assignments=operator_family_assignments,
        stdout_tail=stdout_tail,
        candidate_rejections=candidate_rejections,
    )


def _raise_if_too_large(path: Path) -> None:
    if path.stat().st_size > MAX_FILE_SIZE:
        raise SandboxEscapeError(f"File {path.name} exceeds {MAX_FILE_SIZE} byte limit")


def _verify_parents_untouched(parents_dir: Path, pre_snapshot: dict[str, str]) -> None:
    """Verify no files were added, removed, or modified in the parents directory.

    Compares SHA-256 hashes captured before execution against the current state.
    """
    post_snapshot = _snapshot_dir(parents_dir)
    if post_snapshot != pre_snapshot:
        added = set(post_snapshot) - set(pre_snapshot)
        removed = set(pre_snapshot) - set(post_snapshot)
        modified = {
            name
            for name in set(pre_snapshot) & set(post_snapshot)
            if pre_snapshot[name] != post_snapshot[name]
        }
        parts: list[str] = []
        if added:
            parts.append(f"added: {added}")
        if removed:
            parts.append(f"removed: {removed}")
        if modified:
            parts.append(f"modified: {modified}")
        raise SandboxEscapeError(f"Parents directory tampered: {', '.join(parts)}")


def _snapshot_tree(root: Path) -> set[Path]:
    """Recursively collect all file and directory paths under root."""
    return {p for p in root.rglob("*")}


def _detect_escape_writes(
    wrapper: Path,
    pre_exec_files: set[Path],
    staging: Path,
) -> None:
    """Detect files written outside the staging directory by the subprocess.

    Recursively walks the entire wrapper tree and compares against the
    pre-execution snapshot. Any new file outside staging is an escape.
    """
    post_exec_files = _snapshot_tree(wrapper)
    new_files = post_exec_files - pre_exec_files
    staging_resolved = staging.resolve()

    escaped = [p for p in new_files if not p.resolve().is_relative_to(staging_resolved)]
    if escaped:
        names = [str(p.relative_to(wrapper)) for p in escaped]
        raise SandboxEscapeError(f"Files written outside staging directory: {names}")


# ---------------------------------------------------------------------------
# Sandbox Exceptions
# ---------------------------------------------------------------------------


class SandboxError(Exception):
    """Base exception for sandbox failures."""


class SandboxStaticViolation(SandboxError):
    """Static analysis found forbidden patterns in the proposal script."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        super().__init__(f"Static violations: {violations}")


class SandboxTimeoutError(SandboxError):
    """Proposal script exceeded execution timeout."""


class SandboxEscapeError(SandboxError):
    """Post-execution validation detected an escape attempt."""


class SandboxExecutionError(SandboxError):
    """Proposal script exited with non-zero return code."""


class SandboxWorkspaceTooLargeError(SandboxError):
    """Persistent workspace exceeded ``WORKSPACE_SIZE_CAP_BYTES`` on copy-back."""


__all__ = [
    "ALLOWED_IMPORTS",
    "FORBIDDEN_CALLS",
    "FORBIDDEN_IMPORT_PREFIXES",
    "FORBIDDEN_MODULES",
    "FORBIDDEN_NAMES",
    "MAX_CANDIDATES",
    "MAX_FILE_SIZE",
    "STDERR_CAPTURE_BYTES",
    "STDOUT_TAIL_BYTES",
    "WORKSPACE_SIZE_CAP_BYTES",
    "SandboxError",
    "SandboxEscapeError",
    "SandboxExecutionError",
    "SandboxOSError",
    "SandboxResult",
    "SandboxStaticViolation",
    "SandboxTimeoutError",
    "SandboxWorkspaceTooLargeError",
    "UnsupportedSandboxPlatform",
    "describe_sandbox_policy",
    "execute_sandboxed",
    "validate_static",
]
