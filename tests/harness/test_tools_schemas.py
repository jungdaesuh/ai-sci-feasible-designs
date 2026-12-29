"""Tests for the OpenAI function-tool schemas of the leaf tool surface.

These guard the contract a tool-calling model (Sakana Fugu) and the governor
adapter depend on: every emitted schema is well-formed, every name is a real
registered tool, the ALM refine and evaluate_boundary tools are gated by
their enable flags, and each tool's required args track its handler in
``harness/tools.py``.
"""

from __future__ import annotations

import itertools

from harness.tools import TOOL_NAMES, leaf_tool_catalog_markdown, leaf_tool_schemas

_ALM_REFINE_TOOL_NAME = "refine_with_alm_ngopt"
_EVAL_PROBE_TOOL_NAME = "evaluate_boundary"

_GATE_COMBINATIONS = list(itertools.product((False, True), repeat=2))


def _by_name(schemas: list[dict]) -> dict[str, dict]:
    return {s["function"]["name"]: s for s in schemas}


def test_every_schema_is_well_formed() -> None:
    for alm, probe in _GATE_COMBINATIONS:
        schemas = leaf_tool_schemas(alm_refine_enabled=alm, eval_probe_enabled=probe)
        assert schemas, "expected a non-empty schema list"
        names = [schema["function"]["name"] for schema in schemas]
        assert len(names) == len(set(names)), "duplicate tool names emitted"
        for schema in schemas:
            assert schema["type"] == "function"
            fn = schema["function"]
            assert isinstance(fn["name"], str) and fn["name"]
            assert isinstance(fn["description"], str) and fn["description"]
            params = fn["parameters"]
            assert params["type"] == "object"
            assert isinstance(params["properties"], dict)
            assert isinstance(params["required"], list)
            # Required args must be declared properties.
            assert set(params["required"]) <= set(params["properties"])


def test_tagged_direct_write_advertises_required_strategy_for_both_clients() -> None:
    flags = dict(
        alm_refine_enabled=True, eval_probe_enabled=True, require_strategy_tags=True
    )
    schema = _by_name(leaf_tool_schemas(**flags))["write_candidate"]["function"]
    assert "operator_family" in schema["parameters"]["required"]
    assert (
        "write_candidate(filename, boundary, operator_family)"
        in leaf_tool_catalog_markdown(**flags)
    )


def test_schema_names_match_registry_exactly_with_all_gates_enabled() -> None:
    """Name-parity: with every gate on, the SET of exposed schemas equals
    the handler registry.

    With both ALM refinement and the eval probe enabled, every registered
    handler in ``TOOL_NAMES`` is a leaf tool, and ``_LEAF_TOOL_SPECS`` keys
    are byte-identical to the handler registry — so the emitted schema names
    must equal ``TOOL_NAMES`` exactly. This catches drift in *either*
    direction: a handler added without a schema (shrinks the LHS) or a schema
    added without a handler (``leaf_tool_schemas`` filters those out, shrinking
    the LHS the same way).
    """
    names = {
        s["function"]["name"]
        for s in leaf_tool_schemas(alm_refine_enabled=True, eval_probe_enabled=True)
    }
    assert names == TOOL_NAMES


def test_catalog_markdown_matches_gated_schema_contract() -> None:
    """ReAct models discover the same tools and descriptions as native models."""
    for alm, probe in _GATE_COMBINATIONS:
        schemas = leaf_tool_schemas(alm_refine_enabled=alm, eval_probe_enabled=probe)
        catalog = leaf_tool_catalog_markdown(
            alm_refine_enabled=alm, eval_probe_enabled=probe
        )
        catalog_lines = catalog.splitlines()
        catalog_names = {
            line.removeprefix("- ").split("(", 1)[0] for line in catalog_lines
        }
        assert catalog_names == {schema["function"]["name"] for schema in schemas}
        for schema in schemas:
            function = schema["function"]
            line = next(
                line
                for line in catalog_lines
                if line.startswith(f"- {function['name']}(")
            )
            assert line.endswith(" — " + function["description"])


def test_alm_refine_tool_is_gated() -> None:
    without = _by_name(
        leaf_tool_schemas(alm_refine_enabled=False, eval_probe_enabled=True)
    )
    with_alm = _by_name(
        leaf_tool_schemas(alm_refine_enabled=True, eval_probe_enabled=True)
    )

    assert _ALM_REFINE_TOOL_NAME not in without
    assert _ALM_REFINE_TOOL_NAME in with_alm

    # Enabling ALM adds exactly the one ALM tool and nothing else.
    added = set(with_alm) - set(without)
    assert added == {_ALM_REFINE_TOOL_NAME}


def test_write_file_is_always_present() -> None:
    """write_file is an always-on tool (no enable gate), so it appears in the
    schema surface for every gate combination — unlike ALM/eval-probe."""
    for alm, probe in _GATE_COMBINATIONS:
        names = _by_name(
            leaf_tool_schemas(alm_refine_enabled=alm, eval_probe_enabled=probe)
        )
        assert "write_file" in names


def test_eval_probe_tool_is_gated() -> None:
    without = _by_name(
        leaf_tool_schemas(alm_refine_enabled=True, eval_probe_enabled=False)
    )
    with_probe = _by_name(
        leaf_tool_schemas(alm_refine_enabled=True, eval_probe_enabled=True)
    )

    assert _EVAL_PROBE_TOOL_NAME not in without
    assert _EVAL_PROBE_TOOL_NAME in with_probe

    # Enabling the probe adds exactly the one probe tool and nothing else.
    added = set(with_probe) - set(without)
    assert added == {_EVAL_PROBE_TOOL_NAME}


def test_required_args_match_handlers() -> None:
    by_name = _by_name(
        leaf_tool_schemas(alm_refine_enabled=True, eval_probe_enabled=True)
    )

    def required(name: str) -> list[str]:
        return by_name[name]["function"]["parameters"]["required"]

    assert required("query_db") == ["sql"]
    assert required("done") == ["reason"]
    assert required("stop_run") == ["reason"]
    assert required("read_file") == ["path"]
    assert required("list_files") == ["glob"]
    assert required("search_archive") == ["query"]
    assert required("expand_lineage") == ["root_sha"]
    assert required("run_python") == ["code"]
    assert required("write_notes") == ["content"]
    assert required("write_file") == ["path", "content"]
    assert required(_ALM_REFINE_TOOL_NAME) == ["boundary_sha"]
    assert required(_EVAL_PROBE_TOOL_NAME) == ["boundary"]

    write_required = set(required("write_candidate"))
    assert {"filename", "boundary"} <= write_required


def test_write_candidate_boundary_schema_matches_candidate_contract() -> None:
    by_name = _by_name(
        leaf_tool_schemas(alm_refine_enabled=True, eval_probe_enabled=True)
    )
    boundary = by_name["write_candidate"]["function"]["parameters"]["properties"][
        "boundary"
    ]
    assert boundary["type"] == "object"
    props = boundary["properties"]
    assert props["r_cos"]["type"] == "array"
    assert props["z_sin"]["type"] == "array"
    assert props["n_field_periods"]["type"] == "integer"
    assert props["is_stellarator_symmetric"]["type"] == "boolean"
    assert set(boundary["required"]) == {
        "r_cos",
        "z_sin",
        "n_field_periods",
        "is_stellarator_symmetric",
    }


def test_optional_args_are_not_required() -> None:
    by_name = _by_name(
        leaf_tool_schemas(alm_refine_enabled=True, eval_probe_enabled=True)
    )

    def schema(name: str) -> dict:
        return by_name[name]["function"]["parameters"]

    # expand_strategy: only sha is required; include_candidates/n_candidates optional.
    expand = schema("expand_strategy")
    assert expand["required"] == ["sha"]
    assert {"include_candidates", "n_candidates"} <= set(expand["properties"])

    # list_recent_lessons takes only an optional n.
    lessons = schema("list_recent_lessons")
    assert lessons["required"] == []
    assert "n" in lessons["properties"]

    # ALM refine: mode/feasibility_target/constraint_priorities/num_workers optional.
    alm = schema(_ALM_REFINE_TOOL_NAME)
    assert alm["required"] == ["boundary_sha"]
    assert {
        "mode",
        "feasibility_target",
        "constraint_priorities",
        "num_workers",
    } <= set(alm["properties"])
    assert alm["properties"]["mode"]["enum"] == ["scout", "refine", "thorough"]
    assert alm["properties"]["feasibility_target"]["enum"] == [
        "any",
        "minimize_objective",
    ]

    # evaluate_boundary: only boundary is required; fidelity is an optional enum.
    probe = schema(_EVAL_PROBE_TOOL_NAME)
    assert probe["required"] == ["boundary"]
    assert probe["properties"]["fidelity"]["enum"] == ["low", "high"]
