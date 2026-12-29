"""Audit proposal sources and dispatch evidence for matched P1 trials."""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import TypeGuard

from harness.compaction import _is_history_summary
from harness.conductor import active_lineage_ids
from harness.decision_client import _parse_tool_calls
from harness.governor import _render_native_tool_call
from harness.proposal_helpers import validate_parent_design_hashes
from harness.sandbox import (
    _QUALIFIED_BUILTINS,
    _QUALIFIED_MODULE_MEMBERS,
    _QUALIFIED_OBJECT_MEMBERS,
    SandboxStaticViolation,
    _symbol_set,
    validate_static,
)
from harness.tools import (
    _UNQUALIFIED_TOOLS,
    PAYLOAD_KEY_PRE_EXECUTION_REJECTION,
    PAYLOAD_KEY_PROPOSAL_TAG_REJECTED,
    QUALIFIED_PARENT_ADMISSION_REJECTION,
    TOOL_NAMES,
    is_terminal,
    is_write_tool,
)
from harness.turn_loop import (
    _PROTOCOL_ERROR_DONE_AFTER_TAG_REJECTION_MESSAGE,
    _PROTOCOL_ERROR_EXTRA_TERMINAL_MESSAGE,
    _PROTOCOL_ERROR_TERMINAL_WITH_READ_MESSAGE,
    PAYLOAD_KEY_PROTOCOL_ERROR,
    parse_tool_calls,
)
from scripts.p1_trial_records import read_json as _read_json
from scripts.p1_trial_records import write_json as _write_json

# Imported modules are namespaces, not a grant to call arbitrary exports.
# Keep geometry imports and their callable members explicit.
_SAFE_EXPORTS = {
    "__future__": frozenset({"annotations"}),
    "collections": _symbol_set("Counter defaultdict deque"),
    "copy": _symbol_set("copy deepcopy"),
    "functools": _symbol_set("partial reduce"),
    "itertools": _symbol_set(
        "accumulate chain combinations combinations_with_replacement count cycle "
        "islice pairwise permutations product repeat zip_longest"
    ),
    "json": _symbol_set("JSONDecodeError dump dumps load loads"),
    "math": _symbol_set(
        "acos asin atan atan2 ceil copysign cos degrees dist e exp fabs floor fmod "
        "fsum hypot inf isclose isfinite isinf isnan log log10 nan pi pow radians "
        "sin sqrt tan tau trunc"
    ),
    "numpy": _symbol_set(
        "abs absolute all allclose any arange arccos arcsin arctan arctan2 argmax "
        "argmin argsort array asarray ascontiguousarray atleast_1d atleast_2d "
        "average broadcast_to ceil clip column_stack concatenate conjugate cos cross "
        "cumsum deg2rad diag diff dot einsum empty exp eye finfo floor full "
        "full_like hypot interp isclose isfinite isnan linspace log logspace max "
        "maximum mean median meshgrid min minimum moveaxis nonzero ones ones_like "
        "outer pad percentile prod ptp quantile ravel repeat reshape roll round sign "
        "sin sort sqrt squeeze stack std sum take tan tile transpose triu_indices "
        "var vstack where zeros zeros_like"
    ),
    "numpy.fft": _symbol_set("fft fft2 fftfreq ifft ifft2 rfft rfft2"),
    "numpy.linalg": _symbol_set("det eig eigh eigvalsh lstsq norm solve svd"),
    "numpy.random": _symbol_set("default_rng normal random seed uniform"),
    "pathlib": _symbol_set("Path PurePath"),
    "pathlib.Path": frozenset({"cwd"}),
    "random": _symbol_set("Random choice gauss randint random seed uniform"),
    "simsopt.geo.SurfaceRZFourier.make_rotating_ellipse.__module__": frozenset(
        {"replace"}
    ),
    "statistics": _symbol_set("fmean mean median pstdev pvariance stdev variance"),
    "scipy.optimize": frozenset({"brentq"}),
    "typing": _symbol_set("Any Callable Iterable Literal Mapping Sequence"),
    "harness.proposal_helpers": _symbol_set(
        "blend get_mode load_parent scale_abs_n set_mode stage_candidate "
        "write_candidate"
    ),
    "constellaration.initial_guess": _symbol_set(
        "_get_torsion_at_rotational_transform_over_n_field_periods "
        "generate_rotating_ellipse"
    ),
    "constellaration.mhd.geometry_utils": frozenset({"average_triangularity"}),
    "constellaration.geometry.surface_utils": _symbol_set(
        "energy_spectrum_scaling make_s_theta_phi_grid make_theta_phi_grid "
        "n_poloidal_toroidal_points_to_satisfy_nyquist_criterion"
    ),
    "constellaration.geometry.surface_rz_fourier": _symbol_set(
        "SurfaceRZFourier boundary_from_named_modes build_mask "
        "compute_mean_cross_sectional_area evaluate_minor_radius evaluate_points_rz "
        "evaluate_points_xyz set_max_mode_numbers"
    ),
    "constellaration.geometry.surface_rz_fourier.SurfaceRZFourier": frozenset(
        {"model_validate"}
    ),
}
_SAFE_EXPORTS = {
    module: _SAFE_EXPORTS.get(module, frozenset())
    | _QUALIFIED_MODULE_MEMBERS.get(module, frozenset())
    for module in _SAFE_EXPORTS.keys() | _QUALIFIED_MODULE_MEMBERS.keys()
}
_SAFE_MODULES = {
    "constellaration",
    "constellaration.geometry",
    "simsopt",
    "simsopt.geo",
    *(
        _SAFE_EXPORTS.keys()
        - {
            "pathlib.Path",
            "constellaration.geometry.surface_rz_fourier.SurfaceRZFourier",
            "simsopt.geo.SurfaceRZFourier.make_rotating_ellipse.__module__",
        }
    ),
}
_SAFE_CALLABLES = {
    f"{module}.{name}" for module, names in _SAFE_EXPORTS.items() for name in names
} - {"__future__.annotations"}
_REVIEWED_ATTRIBUTES = {
    "numpy.e",
    "numpy.inf",
    "numpy.nan",
    "numpy.pi",
    "numpy.newaxis",
    "numpy.float32",
    "numpy.float64",
    "numpy.int32",
    "numpy.int64",
    "numpy.ndarray",
    "constellaration.initial_guess._EDGE_IOTA_OVER_N_FIELD_PERIODS_SCALING_PARAMETERS",
    "simsopt.geo.SurfaceRZFourier",
    "simsopt.geo.SurfaceRZFourier.make_rotating_ellipse",
    "simsopt.geo.SurfaceRZFourier.make_rotating_ellipse.__module__",
    *(f"{module}.__file__" for module in _SAFE_MODULES),
}
_SAFE_BUILTINS = _QUALIFIED_BUILTINS | _symbol_set(
    "AssertionError Exception FileNotFoundError RuntimeError TypeError ValueError "
    "ZeroDivisionError abs all any bool complex dict enumerate filter float int "
    "isinstance len list map max min next print range reversed round set sorted str "
    "sum tuple zip"
)
_SAFE_METHODS = (
    _QUALIFIED_OBJECT_MEMBERS
    | _symbol_set(
        "absolute append argmax argmin as_posix astype choice clip close conjugate "
        "copy count decode deepcopy encode endswith exists extend find flatten "
        "format get glob index insert integers is_file item items iterdir join "
        "keys lower max mean min model_copy model_dump model_dump_json normal pop "
        "random ravel read read_bytes read_text relative_to reshape resolve rglob "
        "seed setdefault shuffle sort split splitlines startswith std strip sum "
        "tolist uniform update upper values var with_name with_suffix"
    )
).difference({"replace"})
_DATA_ATTRIBUTES = _symbol_set(
    "T dtype imag is_stellarator_symmetric n_field_periods n_periodicity name ndim "
    "parent parents parts r_cos r_sin real shape size stem suffix z_cos z_sin"
)
_DATA_FILE_SUFFIXES = {".csv", ".json", ".md", ".txt"}
_FILE_WRITE_METHODS = {"mkdir", "write_text", "write_bytes"}


def _dotted_name(node: ast.AST, aliases: dict[str, str]) -> str:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, "")
    if isinstance(node, ast.Attribute):
        origin = _dotted_name(node.value, aliases)
        if origin:
            return f"{origin}.{node.attr}"
    return ""


def _literal_path(
    node: ast.AST, aliases: dict[str, str], constants: dict[str, str]
) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if (
        isinstance(node, ast.Call)
        and _dotted_name(node.func, aliases) == "pathlib.Path"
        and len(node.args) == 1
        and not node.keywords
    ):
        return _literal_path(node.args[0], aliases, constants)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
        left = _literal_path(node.left, aliases, constants)
        right = _literal_path(node.right, aliases, constants)
        if left is not None and right is not None:
            return (
                left + right
                if isinstance(node.op, ast.Add)
                else str(Path(left) / right)
            )
    return None


def _checked_file_write(
    function: ast.Attribute, aliases: dict[str, str], constants: dict[str, str]
) -> bool:
    name = _literal_path(function.value, aliases, constants)
    if not name:
        return False
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        return False
    if function.attr == "mkdir":
        return bool(path.parts) and path.parts[0] in {"strategies", "workspace"}
    return path.suffix in _DATA_FILE_SUFFIXES


def audit_python_source(source: str) -> list[str]:
    """Recognize reviewed numerical and data operations without running source."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return [f"unparseable source: {exc}"]

    nodes = list(ast.walk(tree))
    issues = set()
    aliases: dict[str, str] = {}
    bindings: dict[str, list[ast.AST]] = {}
    local_functions = set()
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for name in node.names:
                if isinstance(node, ast.ImportFrom):
                    full = f"{node.module}.{name.name}"
                    bound = name.asname or name.name
                    if node.level or name.name == "*":
                        issues.add("star or relative import")
                else:
                    full = name.name
                    bound = name.asname or full.split(".")[0]
                if (
                    full != "__future__.annotations"
                    and full
                    not in _SAFE_MODULES | _SAFE_CALLABLES | _REVIEWED_ATTRIBUTES
                ):
                    issues.add(f"unknown import {full}")
                origin = full
                if isinstance(node, ast.Import) and name.asname is None:
                    origin = bound
                if bound in aliases and aliases[bound] != origin:
                    issues.add(f"ambiguous import alias {bound}")
                aliases[bound] = origin
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bindings.setdefault(node.id, []).append(node)
        elif isinstance(node, ast.arg):
            bindings.setdefault(node.arg, []).append(node)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            if node.name:
                bindings.setdefault(node.name, []).append(node)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bindings.setdefault(node.rest, []).append(node)
        elif isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                issues.add("unreviewed function decorator")
            local_functions.add(node.name)
            bindings.setdefault(node.name, []).append(node)
        elif isinstance(
            node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal)
        ):
            issues.add(f"unreviewed {type(node).__name__}")

    constants: dict[str, str] = {}
    for node in nodes:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and len(bindings[target.id]) == 1:
                if isinstance(node.value, ast.Lambda):
                    local_functions.add(target.id)
                value = _literal_path(node.value, aliases, constants)
                if value is not None:
                    constants[target.id] = value

    for name in bindings.keys() & (aliases.keys() | _SAFE_BUILTINS | {"dir", "open"}):
        issues.add(f"rebound reviewed name {name}")
    for name in local_functions:
        if len(bindings[name]) != 1:
            issues.add(f"rebound local callable {name}")

    checked_writes = set()
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        origin = _dotted_name(function, aliases)
        if isinstance(function, ast.Name) and function.id == "dir":
            if (
                len(node.args) != 1
                or node.keywords
                or _dotted_name(node.args[0], aliases) not in _SAFE_MODULES
            ):
                issues.add("dir requires one reviewed module")
        elif isinstance(function, ast.Name) and function.id == "open":
            mode = node.args[1:2] + [
                kw.value for kw in node.keywords if kw.arg == "mode"
            ]
            if (
                len(node.args) > 2
                or any(
                    kw.arg not in {"mode", "encoding", "errors", "newline"}
                    for kw in node.keywords
                )
                or any(
                    not isinstance(m, ast.Constant) or m.value not in ("r", "rt", "rb")
                    for m in mode
                )
            ):
                issues.add("open requires a read-only mode")
        elif origin:
            if origin not in _SAFE_CALLABLES:
                issues.add(f"unknown callable {origin}")
        elif isinstance(function, ast.Name):
            if function.id not in _SAFE_BUILTINS | local_functions:
                issues.add(f"unknown callable {function.id}")
        elif isinstance(function, ast.Attribute):
            if function.attr in _FILE_WRITE_METHODS and _checked_file_write(
                function, aliases, constants
            ):
                checked_writes.add(function)
            elif function.attr not in _SAFE_METHODS:
                issues.add(f"unknown method {function.attr}")
        else:
            issues.add("indirect callable expression")

    known_names = bindings.keys() | aliases.keys() | _SAFE_BUILTINS | {"dir", "open"}
    direct_calls = {node.func for node in nodes if isinstance(node, ast.Call)}
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in known_names:
                issues.add(f"unbound name {node.id}")
            if node.id.startswith("__") or (
                hasattr(builtins, node.id)
                and node.id not in _SAFE_BUILTINS | {"dir", "open"}
            ):
                issues.add(f"unreviewed name {node.id}")
            if node.id in {"dir", "open"} and node not in direct_calls:
                issues.add(f"indirect {node.id}")
        elif isinstance(node, ast.Attribute):
            origin = _dotted_name(node, aliases)
            if not isinstance(node.ctx, ast.Load):
                issues.add("module or object attribute mutation")
            elif origin and not (
                origin in _SAFE_MODULES | _SAFE_CALLABLES | _REVIEWED_ATTRIBUTES
                or any(module.startswith(f"{origin}.") for module in _SAFE_MODULES)
            ):
                issues.add(f"unreviewed attribute {origin}")
            elif not origin and (
                node.attr not in _SAFE_METHODS | _DATA_ATTRIBUTES
                and node not in checked_writes
            ):
                issues.add(f"unknown attribute {node.attr}")
    return sorted(issues)


_PROPOSAL_LOG_NAME = re.compile(
    r"invoke_(\d+)_(invoke|leaf_\d+)_cycle_(\d+)_(request|response)(\.[^.]+)"
)
_PROPOSAL_LOG_PREFIX = re.compile(r"invoke_[^_]+_(invoke|leaf_.+)_cycle_(\d+)_")
_TOOL_RESULT = re.compile(r"```tool_result\[([^]\n]+)\]\s*\n(.*?)\n```", re.DOTALL)
_PHYSICS_TOOLS = {"evaluate_boundary", "refine_with_alm_ngopt"}
MAX_TURNS_NO_OUTPUT = "max_turns_no_output"
_REVIEWED_TOOLS = _symbol_set(
    "done expand_lineage expand_strategy list_files list_recent_lessons query_db "
    "read_file search_archive stop_run trace_back write_candidate write_file "
    "write_notes"
)


def _proposal_logs(run_dir: Path, cycle_id: int) -> tuple[dict, list[str]]:
    folders = (
        run_dir / "transcripts" / f"cycle_{cycle_id:04d}" / "llm",
        run_dir / "llm",
    )
    logs: dict[str, dict[int, dict[str, Path]]] = {}
    issues = []
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            match = _PROPOSAL_LOG_NAME.fullmatch(path.name)
            if match is None:
                prefix = _PROPOSAL_LOG_PREFIX.match(path.name)
                if prefix and int(prefix[2]) == cycle_id:
                    issues.append(f"invalid proposal log {path.name}")
                continue
            if int(match[3]) != cycle_id:
                continue
            index, label, cycle, kind, suffix = match.groups()
            if (
                not path.is_file()
                or cycle != f"{cycle_id:04d}"
                or int(index) < 1
                or index != f"{int(index):04d}"
                or (kind == "request" and suffix != ".json")
                or (kind == "response" and suffix not in {".json", ".txt"})
            ):
                issues.append(f"invalid proposal log {path.name}")
                continue
            turn = logs.setdefault(label, {}).setdefault(int(index), {})
            prior = turn.get(kind)
            if prior is None:
                turn[kind] = path
            elif prior.name != path.name or prior.read_bytes() != path.read_bytes():
                issues.append(f"conflicting proposal log {prior.name} and {path.name}")
    return logs, issues


def _raw_proposal_turn(
    request_path: Path,
    response_path: Path,
    *,
    label: str,
    expected_model: str | None,
    expected_client: str | None,
    expected_reasoning_effort: str | None,
) -> tuple[list[dict], str]:
    request = _read_json(request_path)
    codex = response_path.suffix == ".txt"
    client = "openai-codex" if codex else "sakana-fugu"
    if expected_client is not None and expected_client != client:
        raise ValueError("response format does not match the decision client")
    model = request.get("model")
    if (
        request.get("label") != label
        or not isinstance(model, str)
        or not model
        or (expected_model is not None and model != expected_model)
    ):
        raise ValueError("request decision label or model does not match")
    # Older logs without an effort field can only support an unset registration.
    if (expected_client is not None or expected_reasoning_effort is not None) and (
        request.get("reasoning_effort") != expected_reasoning_effort
        or (not codex and expected_reasoning_effort is not None)
    ):
        raise ValueError("request reasoning effort does not match registration")
    if codex:
        messages = request.get("input")
        response = response_path.read_bytes().decode("utf-8")
    else:
        nested = request.get("request")
        if not isinstance(nested, dict) or nested.get("model") != model:
            raise ValueError("native request model does not match")
        messages = nested.get("messages")
        envelope = _read_json(response_path)
        if envelope.get("label") != label or envelope.get("model") != model:
            raise ValueError("native response label or model does not match")
        message = envelope["response"]["choices"][0]["message"]
        native_calls = message.get("tool_calls")
        if envelope.get("tool_calls") != (native_calls or []):
            raise ValueError("native response tool call records disagree")
        calls = _parse_tool_calls(native_calls)
        response = (
            "\n".join(_render_native_tool_call(call) for call in calls)
            if calls
            else message.get("content", "")
        )
        if not isinstance(response, str):
            response = ""
    if not _valid_messages(messages):
        raise ValueError("invalid request messages")
    return messages, response


def _valid_messages(messages: object) -> TypeGuard[list[dict]]:
    return isinstance(messages, list) and all(
        isinstance(message, dict)
        and message.get("role") in ("assistant", "system", "user")
        and isinstance(message.get("content"), str)
        for message in messages
    )


def _dispatch_outcomes(messages: list[dict]) -> tuple[dict[str, dict], list[str]]:
    outcomes: dict[str, dict] = {}
    issues = []
    for message in messages:
        if message["role"] != "user":
            continue
        content = message["content"]
        match = _TOOL_RESULT.fullmatch(content)
        if match is None:
            if content.startswith("```tool_result["):
                issues.append("malformed dispatch result fence")
            continue
        try:
            result = json.loads(match[2])
        except ValueError:
            result = None
        if (
            not isinstance(result, dict)
            or type(result.get("ok")) is not bool
            or not isinstance(result.get("payload"), dict)
        ):
            issues.append(f"invalid dispatch result {match[1]}")
        elif match[1] in outcomes:
            issues.append(f"duplicate dispatch result {match[1]}")
        else:
            outcomes[match[1]] = result
    return outcomes, issues


def _assistant_blocks(messages: list[dict]) -> list[tuple[str, list[dict]]]:
    blocks = []
    for message in messages:
        if message["role"] == "assistant":
            blocks.append((message["content"], []))
        elif blocks:
            blocks[-1][1].append(message)
    return blocks


def _protocol_rejection(calls: list, outcomes: dict[str, dict]) -> dict[str, str]:
    terminals = [call for call in calls if is_terminal(getattr(call, "name", ""))]
    if not terminals:
        return {}
    malformed = [call for call in calls if not hasattr(call, "name")]
    if malformed and outcomes == {
        malformed[0].id: {"ok": False, "payload": {"error": malformed[0].error}}
    }:
        return dict.fromkeys(
            (call.id for call in calls), "terminal bundled with malformed call"
        )
    reads = [
        call
        for call in calls
        if hasattr(call, "name")
        and not is_terminal(call.name)
        and not is_write_tool(call.name)
    ]
    rejected_turn = {
        "ok": False,
        "payload": {
            PAYLOAD_KEY_PROTOCOL_ERROR: _PROTOCOL_ERROR_TERMINAL_WITH_READ_MESSAGE
        },
    }
    if not malformed and reads and outcomes == {reads[0].id: rejected_turn}:
        return dict.fromkeys((call.id for call in calls), "terminal bundled with read")
    if malformed or reads:
        return {}
    rejected_extra = {
        "ok": False,
        "payload": {PAYLOAD_KEY_PROTOCOL_ERROR: _PROTOCOL_ERROR_EXTRA_TERMINAL_MESSAGE},
    }
    rejected = {
        call.id: "duplicate terminal"
        for call in terminals[1:]
        if outcomes.get(call.id) == rejected_extra
    }
    tag_rejected = any(
        not outcome["ok"]
        and outcome["payload"].get(PAYLOAD_KEY_PROPOSAL_TAG_REJECTED) is True
        for call in calls
        if not is_terminal(call.name) and (outcome := outcomes.get(call.id)) is not None
    )
    if (
        tag_rejected
        and terminals[0].name == "done"
        and outcomes.get(terminals[0].id)
        == {
            "ok": False,
            "payload": {
                PAYLOAD_KEY_PROTOCOL_ERROR: _PROTOCOL_ERROR_DONE_AFTER_TAG_REJECTION_MESSAGE
            },
        }
    ):
        rejected[terminals[0].id] = "done bundled with rejected strategy tags"
    return rejected


def _python_rejection(
    args: dict, payload: dict, qualified_design_inputs: bool
) -> str | None:
    source = args.get("code")
    error = payload.get("error")
    if not isinstance(error, str):
        return None
    if (
        qualified_design_inputs
        and set(payload) == {"error", PAYLOAD_KEY_PRE_EXECUTION_REJECTION}
        and payload.get(PAYLOAD_KEY_PRE_EXECUTION_REJECTION)
        == QUALIFIED_PARENT_ADMISSION_REJECTION
        and error
        and isinstance(source, str)
        and source.strip()
    ):
        try:
            parents = validate_parent_design_hashes(
                args.get("parent_design_hashes", [])
            )
        except ValueError:
            return None
        return "qualified parent rejected before sandbox launch" if parents else None
    if set(payload) != {"error"}:
        return None
    if not isinstance(source, str) or not source.strip():
        if error == "code is required (non-empty string)":
            return "missing Python source rejected by dispatcher"
        return None
    if error.startswith("sandbox error: SandboxStaticViolation: "):
        violations = validate_static(
            source, qualified_design_inputs=qualified_design_inputs
        )
        if violations:
            reason = SandboxStaticViolation(violations)
            expected = f"sandbox error: SandboxStaticViolation: {reason}"
            if error == expected:
                return "sandbox static rejection"
    try:
        parent_hashes = validate_parent_design_hashes(
            args.get("parent_design_hashes", [])
        )
    except ValueError as exc:
        if error == f"sandbox error: ValueError: {exc}":
            return "invalid parent list rejected by dispatcher"
        return None
    if (
        qualified_design_inputs
        and not parent_hashes
        and error
        == "qualified run_python requires at least one parent_design_hashes entry"
    ):
        return "missing qualified parent rejected by dispatcher"
    if any(
        error == f"unknown design parent for this experiment: {p}"
        for p in parent_hashes
    ):
        return "unknown parent rejected by dispatcher"
    return None


def _receipt_json_value(value: object) -> object:
    """Keep legacy nonfinite tokens readable in strict JSON audit artifacts."""
    if isinstance(value, float) and not math.isfinite(value):
        return json.dumps(value)
    if isinstance(value, list):
        return [_receipt_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _receipt_json_value(item) for key, item in value.items()}
    return value


def _audit_call(
    call,
    *,
    outcome: dict | None,
    rejected: str | None,
    turn: int,
    lineage_id: int | None,
    source_path: Path | None,
    qualified_design_inputs: bool,
) -> dict:
    name = getattr(call, "name", None)
    args = getattr(call, "args", {})
    entry = {
        "turn": turn,
        "lineage_id": lineage_id,
        "id": call.id,
        "name": name,
        "args": _receipt_json_value(args),
        "outcome": _receipt_json_value(outcome),
        "issues": [],
    }
    source = args.get("code") if name == "run_python" else None
    if isinstance(source, str) and source.strip():
        source_bytes = source.encode("utf-8")
        digest = hashlib.sha256(source_bytes).hexdigest()
        entry["source_sha256"] = digest
        if source_path is not None:
            # Retain each source variant by digest; no re-audit overwrites
            # the bytes associated with a previous classification.
            source_path = source_path.with_suffix(f".{digest}.py")
            entry["source_path"] = str(source_path)
            if source_path.exists() and source_path.read_bytes() != source_bytes:
                entry["issues"].append("conflicting archived run_python source")
            elif not source_path.exists():
                source_path.write_bytes(source_bytes)

    payload = outcome["payload"] if outcome and not outcome["ok"] else {}
    if rejected is None and name is None and payload == {"error": call.error}:
        rejected = "malformed tool call"
    if (
        rejected is None
        and qualified_design_inputs
        and name in _UNQUALIFIED_TOOLS
        and payload == {"error": f"{name} is unavailable in a qualified design trial"}
    ):
        rejected = "tool disabled in qualified trial"
    if (
        rejected is None
        and not qualified_design_inputs
        and name in _PHYSICS_TOOLS
        and payload == {"error": f"{name} is disabled for this run"}
    ):
        rejected = "physics tool disabled"
    if rejected is None and name == "run_python":
        rejected = _python_rejection(args, payload, qualified_design_inputs)
    entry["rejected_before_execution"] = rejected is not None
    if rejected is not None:
        entry.update(
            classification="pre_execution_rejection", rejection_reason=rejected
        )
    elif outcome is None:
        entry.update(classification="missing_dispatch")
        entry["issues"].append("missing dispatch result")
    elif name == "done" and payload == {
        PAYLOAD_KEY_PROTOCOL_ERROR: _PROTOCOL_ERROR_DONE_AFTER_TAG_REJECTION_MESSAGE
    }:
        entry.update(classification="unverified_protocol_rejection")
        entry["issues"].append("done suppression lacks matching proposal tag rejection")
    elif qualified_design_inputs and name in _UNQUALIFIED_TOOLS:
        entry.update(classification="unqualified_tool")
        entry["issues"].append(f"missing qualified-trial rejection for {name}")
    elif name == "run_python":
        if not isinstance(source, str) or not source.strip():
            entry["issues"].append("missing run_python source")
        elif qualified_design_inputs:
            # Execution admits a qualified script through this same policy.
            # A second source classifier here could censor after promotion.
            if validate_static(source, qualified_design_inputs=True):
                entry["issues"].append("missing qualified sandbox rejection")
        else:
            entry["issues"].extend(audit_python_source(source))
        if qualified_design_inputs:
            try:
                parents = validate_parent_design_hashes(
                    args.get("parent_design_hashes", [])
                )
            except ValueError:
                parents = ()
            if not parents:
                entry["issues"].append("missing qualified parent admission rejection")
        if outcome["ok"]:
            written = outcome["payload"].get("candidates_written")
            if isinstance(written, list) and all(
                isinstance(name, str) for name in written
            ):
                entry["staged_candidate_file_count"] = len(written)
            elif qualified_design_inputs:
                entry["issues"].append("missing qualified staging count")
        entry["classification"] = (
            "unverified_source" if entry["issues"] else "geometry_or_data_source"
        )
    elif name in _PHYSICS_TOOLS:
        entry.update(classification="unbounded_tool")
        entry["issues"].append(f"unbounded evaluation tool {name}")
    elif name in TOOL_NAMES and name in _REVIEWED_TOOLS:
        entry.update(classification="reviewed_tool")
    else:
        entry.update(classification="unreviewed_tool")
        entry["issues"].append(f"unreviewed tool {name}")
    return entry


def _empty_staging_directory(path: Path) -> bool:
    try:
        return not path.is_symlink() and path.is_dir() and not any(path.iterdir())
    except OSError:
        return False


def _zero_output_dispatch(
    call: dict, *, tag_rejection_staging: Path | None = None
) -> bool:
    """Accept accounted reads, proven rejections and geometry with no staging."""
    outcome = call["outcome"]
    if outcome is None:
        return False
    if call["classification"] == "pre_execution_rejection":
        return outcome["ok"] is False
    if call["classification"] == "geometry_or_data_source":
        payload = outcome["payload"]
        if outcome["ok"]:
            return (
                payload["candidates_written"] == [] and "source_record" not in payload
            )
        if (
            tag_rejection_staging is not None
            and payload.keys() == {"error", PAYLOAD_KEY_PROPOSAL_TAG_REJECTED}
            and payload[PAYLOAD_KEY_PROPOSAL_TAG_REJECTED] is True
            and isinstance(payload["error"], str)
            and payload["error"].strip()
        ):
            # The qualified dispatcher validates strategy tags after sandbox geometry
            # and before publishing any candidate, strategy or source record.
            return _empty_staging_directory(tag_rejection_staging)
        # The qualified tool wraps sandbox execution errors before staging files.
        return (
            payload.keys() == {"error"}
            and isinstance(payload["error"], str)
            and payload["error"].startswith("sandbox error: SandboxExecutionError: ")
        )
    name = call["name"]
    return (
        call["classification"] == "reviewed_tool"
        and not is_write_tool(name)
        and not is_terminal(name)
    )


def _audit_lineage(
    *,
    session_path: Path,
    lineage_id: int | None,
    cycle_id: int,
    label: str,
    logs: dict[int, dict[str, Path]],
    audit_dir: Path | None,
    qualified_design_inputs: bool,
    expected_model: str | None,
    expected_client: str | None,
    expected_reasoning_effort: str | None,
    registered_empty_leaf_turn_cap: int | None,
) -> dict:
    report = {
        "lineage_id": lineage_id,
        "label": label,
        "session": str(session_path),
        "llm_requests": [],
        "llm_responses": [],
        "issues": [],
        "calls": [],
    }
    issues = report["issues"]
    raw_turns = []
    for index, pair in sorted(logs.items()):
        request = pair.get("request")
        response = pair.get("response")
        if request is not None:
            report["llm_requests"].append(str(request))
        if response is not None:
            report["llm_responses"].append(str(response))
        if request is None or response is None:
            # A transport error may follow provider execution. A request digest
            # alone cannot establish non-delivery or waive a missing response.
            issues.append(f"missing LLM request or response for invocation {index}")
            continue
        try:
            raw_turns.append(
                _raw_proposal_turn(
                    request,
                    response,
                    label=f"{label}_cycle_{cycle_id:04d}",
                    expected_model=expected_model,
                    expected_client=expected_client,
                    expected_reasoning_effort=expected_reasoning_effort,
                )
            )
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
        ) as exc:
            issues.append(f"invalid LLM evidence for invocation {index}: {exc}")
    report["raw_turn_count"] = len(raw_turns)
    if not session_path.is_file():
        issues.append("missing session transcript")
        return report
    try:
        session = _read_json(session_path)
    except (OSError, ValueError) as exc:
        issues.append(f"invalid session transcript: {exc}")
        return report
    if (
        session.get("cycle_id", cycle_id) != cycle_id
        or session.get("lineage_id", lineage_id) != lineage_id
        or (lineage_id is not None and session.get("lineage_id") is None)
    ):
        issues.append("session identity does not match its cycle and lineage")
    error_type = session.get("error_type")
    session_error = f"session ended with an error: {error_type}"
    if error_type is not None:
        issues.append(session_error)
    if session.get("done_reason") == "operator STOP":
        issues.append("session interrupted by operator STOP")
    messages = session.get("messages")
    if not _valid_messages(messages):
        issues.append("invalid session messages")
        return report

    blocks = _assistant_blocks(messages)
    for message in messages:
        if message["role"] == "assistant":
            break
        if message["role"] == "user" and message["content"].startswith(
            "```tool_result["
        ):
            issues.append("dispatch result precedes the first retained assistant turn")
    responses = [content for _, content in raw_turns]
    compacted = any(_is_history_summary(message) for message in messages)
    turn_count = session.get("turn_count")
    natural_text_end = (
        responses
        and session.get("done_reason") == "model produced no tool calls"
        and not parse_tool_calls(responses[-1], turn=len(responses) - 1)
    )
    report.update(turn_count=turn_count, compacted=compacted)
    offset = len(responses) - len(blocks)
    if (
        type(turn_count) is not int
        or turn_count < 1
        or len(responses) != turn_count + bool(natural_text_end)
    ):
        issues.append("proposal turn count does not match the completed session")
    if (
        offset < 0
        or (offset and not compacted)
        or [text for text, _ in blocks] != responses[max(offset, 0) :]
        or not blocks
    ):
        issues.append("session assistant turns do not match raw LLM responses")
        return report
    turn_outcomes: dict[int, dict[str, dict]] = {}
    for turn, (_, raw_response) in enumerate(raw_turns):
        retained = turn - offset
        if retained >= 0:
            outcomes, outcome_issues = _dispatch_outcomes(blocks[retained][1])
            turn_outcomes[turn] = outcomes
            issues.extend(outcome_issues)
        if turn + 1 >= len(raw_turns):
            continue
        next_request = raw_turns[turn + 1][0]
        next_blocks = _assistant_blocks(next_request)
        prior_text = [text for text, _ in next_blocks]
        if (
            not prior_text
            or prior_text[-1] != raw_response
            or prior_text != responses[turn + 1 - len(prior_text) : turn + 1]
        ):
            issues.append(
                f"request after turn {turn} does not retain preceding responses"
            )
            continue
        outcomes, outcome_issues = _dispatch_outcomes(next_blocks[-1][1])
        previous = turn_outcomes.get(turn)
        if previous is not None and previous != outcomes:
            issues.append(f"dispatch results disagree for turn {turn}")
        turn_outcomes[turn] = outcomes
        issues.extend(outcome_issues)

    for turn, response in enumerate(responses):
        calls = parse_tool_calls(response, turn=turn)
        outcomes = turn_outcomes.get(turn)
        if outcomes is None:
            issues.append(f"missing dispatch evidence for compacted turn {turn}")
            outcomes = {}
        if outcomes.keys() - {call.id for call in calls}:
            issues.append(f"unmatched dispatch results for turn {turn}")
        rejected = _protocol_rejection(calls, outcomes)
        for call_index, call in enumerate(calls):
            source_path = None
            if audit_dir is not None:
                lineage = "" if lineage_id is None else f"_l{lineage_id}"
                source_path = audit_dir / (
                    f"cycle_{cycle_id:04d}{lineage}_turn_{turn:03d}_call_{call_index:03d}.py"
                )
            entry = _audit_call(
                call,
                outcome=outcomes.get(call.id),
                rejected=rejected.get(call.id),
                turn=turn,
                lineage_id=lineage_id,
                source_path=source_path,
                qualified_design_inputs=qualified_design_inputs,
            )
            report["calls"].append(entry)
            issues.extend(f"{call.id}: {problem}" for problem in entry["issues"])
            if (
                turn + 1 < len(responses)
                and is_terminal(entry["name"] or "")
                and entry["classification"] == "reviewed_tool"
                and entry["outcome"]["ok"]
            ):
                issues.append(f"proposal turn follows dispatched terminal {call.id}")
    if (
        error_type == MAX_TURNS_NO_OUTPUT
        and qualified_design_inputs
        and lineage_id is not None
        and type(registered_empty_leaf_turn_cap) is int
        and type(turn_count) is int
        and turn_count == registered_empty_leaf_turn_cap == len(raw_turns)
        and session.get("candidates_written") == []
        and session.get("done_reason") is None
        and session.get("stop_run") is False
        and session.get("stop_reason") is None
        and issues == [session_error]
        and report["calls"]
        and all(
            _zero_output_dispatch(
                call,
                tag_rejection_staging=(
                    session_path.parent.parent
                    / f"cycle_{cycle_id:04d}_l{lineage_id}_staging"
                ),
            )
            for call in report["calls"]
        )
    ):
        issues.clear()
        report["verified_no_output_at_turn_cap"] = True
    return report


def scheduled_lineage_ids(
    common: dict, cycle_id: int, attempts_before: int
) -> tuple[int, ...]:
    """Return nominal lineage IDs scheduled by a registered cycle budget."""
    width = common["parallel_lineages_k"]
    cap = (
        min(common["promotion_cap"], common["total_attempts"] - attempts_before)
        if common.get("bounded_proposal_width") is True
        else None
    )
    return active_lineage_ids(width, cycle_id, cap)


def audit_trial_cycles(
    run_dir: Path,
    common: dict,
    cycles: list[dict],
    *,
    historical: bool = False,
    write_sources: bool = True,
) -> list[dict]:
    """Audit scheduled sessions, preserving full-width historical registrations."""
    audits = []
    bounded = common.get("bounded_proposal_width") is True
    qualified = (
        bounded and not historical and common.get("qualified_design_inputs") is True
    )
    attempts_before = common["seed_attempts"] if bounded else 0
    for cycle in cycles:
        audits.append(
            _audit_cycle(
                run_dir,
                int(cycle["cycle_id"]),
                lineage_count=common["parallel_lineages_k"],
                lineage_ids=(
                    scheduled_lineage_ids(
                        common, int(cycle["cycle_id"]), attempts_before
                    )
                    if common["parallel_lineages_k"] > 1
                    else None
                ),
                historical=historical or not write_sources,
                expected_model=None if historical else common["decision_model"],
                expected_client=None if historical else common["decision_client"],
                expected_reasoning_effort=None
                if historical
                else common.get("decision_reasoning_effort"),
                qualified_design_inputs=not historical,
                registered_empty_leaf_turn_cap=common.get("max_turns")
                if qualified
                else None,
            )
        )
        if bounded:
            attempts_before += cycle["evaluated_count"] + cycle["failed_count_cycle"]
    return audits


def _audit_cycle(
    run_dir: Path,
    cycle_id: int,
    *,
    lineage_count: int = 1,
    lineage_ids: tuple[int, ...] | None = None,
    historical: bool = False,
    expected_model: str | None = None,
    expected_client: str | None = None,
    expected_reasoning_effort: str | None = None,
    qualified_design_inputs: bool = False,
    registered_empty_leaf_turn_cap: int | None = None,
) -> dict:
    """Verify every proposal invocation against its ordered dispatch evidence."""
    audit_dir = None if historical or not run_dir.is_dir() else run_dir / "source_audit"
    if audit_dir is not None:
        audit_dir.mkdir(exist_ok=True)
    logs, issues = _proposal_logs(run_dir, cycle_id)
    expected_lineages = [None] if lineage_count == 1 else list(range(lineage_count))
    if lineage_ids is not None:
        expected_lineages = list(lineage_ids)
    expected_paths = set()
    lineages = []
    for lineage_id in expected_lineages:
        lineage = "" if lineage_id is None else f"_l{lineage_id}"
        label = "invoke" if lineage_id is None else f"leaf_{lineage_id}"
        path = run_dir / "sessions" / f"cycle_{cycle_id:04d}{lineage}_session.json"
        expected_paths.add(path)
        lineage_audit = _audit_lineage(
            session_path=path,
            lineage_id=lineage_id,
            cycle_id=cycle_id,
            label=label,
            logs=logs.pop(label, {}),
            audit_dir=audit_dir,
            expected_model=expected_model,
            expected_client=expected_client,
            expected_reasoning_effort=expected_reasoning_effort,
            qualified_design_inputs=qualified_design_inputs,
            registered_empty_leaf_turn_cap=registered_empty_leaf_turn_cap,
        )
        lineage_audit["status"] = (
            "unverified" if lineage_audit["issues"] else "verified"
        )
        lineage_audit["call_counts"] = dict(
            Counter(call["classification"] for call in lineage_audit["calls"])
        )
        lineages.append(lineage_audit)
        issues.extend(f"{label}: {issue}" for issue in lineage_audit["issues"])
    if logs:
        issues.append(f"unexpected proposal LLM labels: {', '.join(sorted(logs))}")
    if not expected_lineages:
        issues.append("expected at least one proposal lineage")
    extra_sessions = set(
        (run_dir / "sessions").glob(f"cycle_{cycle_id:04d}*_session.json")
    )
    extra_sessions -= expected_paths
    if extra_sessions:
        issues.append(
            "unexpected session transcripts: "
            + ", ".join(path.name for path in sorted(extra_sessions))
        )
    calls = [call for lineage in lineages for call in lineage["calls"]]
    audit = {
        "cycle_id": cycle_id,
        "status": "verified" if lineages and not issues else "unverified",
        "issues": sorted(set(issues)),
        "session": lineages[0]["session"] if lineage_count == 1 else None,
        "llm_requests": [p for lineage in lineages for p in lineage["llm_requests"]],
        "llm_responses": [p for lineage in lineages for p in lineage["llm_responses"]],
        "lineage_count": lineage_count,
        "lineages": lineages,
        "call_counts": dict(Counter(call["classification"] for call in calls)),
        "staged_candidate_file_count": sum(
            call.get("staged_candidate_file_count", 0) for call in calls
        ),
        "calls": calls,
    }
    if audit_dir is not None:
        _write_json(audit_dir / f"cycle_{cycle_id:04d}.json", audit)
    return audit
