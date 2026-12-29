"""Tests for ``build_system_prompt`` MEMORY.md injection (W1D of plan).

MEMORY.md is the 'durable laws' surface (plan §2): facts about VMEC and
the dataset that constrain reality. The governor reads DOMAIN.md at prompt-build
time and ``build_system_prompt`` injects it as a top-level section
between Goal and Domain context. The agent never has to remember to
``read_file`` it.

These tests pin:

* backwards-compat (``memory_md_path=None`` keeps the prompt unchanged),
* missing-file tolerance (governor passes a path that does not exist —
  ``is_file()`` returns False and the block is skipped, no exception),
* content injection (the file contents land verbatim in the prompt),
* placement (after Goal, before Domain context).
"""

from __future__ import annotations

from pathlib import Path

from ai_scientist.problem_profiles import get_problem_profile
from harness.observation import build_system_prompt

P1_PROFILE = get_problem_profile("p1")
P2_PROFILE = get_problem_profile("p2")


class TestMemoryMdInjection:
    def test_build_system_prompt_skips_memory_block_when_path_none(self):
        """Legacy callers (not yet updated to pass ``memory_md_path``)
        must receive the prompt without a ``## Durable laws`` section."""
        prompt = build_system_prompt(P1_PROFILE)
        assert "## Durable laws" not in prompt
        # Sanity check that backwards-compat path still works
        assert "## Goal" in prompt

    def test_build_system_prompt_skips_memory_block_when_file_missing(
        self, tmp_path: Path
    ):
        """Governor may pass a path that does not (yet) exist (e.g. a
        fresh repo without MEMORY.md committed). ``is_file()`` returns
        False, the block is skipped silently — no I/O error propagates
        through prompt assembly."""
        missing = tmp_path / "does_not_exist.md"
        assert not missing.exists()
        prompt = build_system_prompt(P1_PROFILE, memory_md_path=missing)
        assert "## Durable laws" not in prompt

    def test_build_system_prompt_injects_memory_md_content_when_present(
        self, tmp_path: Path
    ):
        """When the file exists, its full text content lands in the
        prompt under the ``## Durable laws (MEMORY.md)`` header.
        Verify both the header and a distinctive content slice."""
        memory = tmp_path / "MEMORY.md"
        body = (
            "# Durable laws (MEMORY.md)\n\n"
            "## NFP self-consistency rule\n\n"
            "Coefficients must match declared n_field_periods.\n\n"
            "## VMEC failure modes\n\n"
            "- 'JACOBIAN_75_TIMES_BAD' means self-intersection.\n"
        )
        memory.write_text(body, encoding="utf-8")
        prompt = build_system_prompt(P1_PROFILE, memory_md_path=memory)
        assert "## Durable laws (MEMORY.md)" in prompt
        # Distinctive payload slices must appear verbatim
        assert "Coefficients must match declared n_field_periods." in prompt
        assert "'JACOBIAN_75_TIMES_BAD'" in prompt

    def test_build_system_prompt_memory_block_placement(self, tmp_path: Path):
        """The block sits between Goal and Domain context per plan §6.6.
        Order: Identity -> Goal -> MEMORY.md -> Domain -> Workflow ->
        Tools -> Schema. Reversing this would either bury durable laws
        behind the workflow directive (low salience) or push the goal
        further from the role identity (forgetting the objective)."""
        memory = tmp_path / "MEMORY.md"
        memory.write_text("# Durable laws\n\nMEMORY-CONTENT-MARKER\n", encoding="utf-8")
        prompt = build_system_prompt(P1_PROFILE, memory_md_path=memory)

        goal_idx = prompt.find("## Goal")
        memory_idx = prompt.find("## Durable laws (MEMORY.md)")
        domain_idx = prompt.find("## Domain context")
        workflow_idx = prompt.find("## Workflow")
        assert 0 <= goal_idx < memory_idx, (
            f"MEMORY.md must come after Goal (goal={goal_idx}, memory={memory_idx})"
        )
        assert memory_idx < domain_idx, (
            f"MEMORY.md must come before Domain context "
            f"(memory={memory_idx}, domain={domain_idx})"
        )
        assert domain_idx < workflow_idx

    def test_build_system_prompt_memory_block_p2_no_domain_context(
        self, tmp_path: Path
    ):
        """P2/P3 do not have a domain-context block. MEMORY.md must
        still inject and sit between Goal and Workflow."""
        memory = tmp_path / "MEMORY.md"
        memory.write_text("# Durable laws\n\nP2-MEMORY-MARKER\n", encoding="utf-8")
        prompt = build_system_prompt(P2_PROFILE, memory_md_path=memory)
        assert "## Durable laws (MEMORY.md)" in prompt
        assert "P2-MEMORY-MARKER" in prompt

        goal_idx = prompt.find("## Goal")
        memory_idx = prompt.find("## Durable laws (MEMORY.md)")
        workflow_idx = prompt.find("## Workflow")
        assert 0 <= goal_idx < memory_idx < workflow_idx

    def test_build_system_prompt_includes_memory_md_when_archive_disabled(
        self, tmp_path: Path
    ):
        """M1 fix: MEMORY.md must inject independently of
        ``StrategyArchiveConfig.enabled``. W2-G hoisted durable laws
        (NFP self-consistency, VMEC failure modes, dataset stats) out of
        ``_P1_DOMAIN_CONTEXT_TEMPLATE`` on the assumption that MEMORY.md
        always loads. Prior to M1, gating injection on ``archive_enabled``
        silently broke the pre-W2 invariant contract when archive=False.

        This test exercises the same callsite shape the governor uses
        when ``StrategyArchiveConfig(enabled=False)``: pass a real
        ``memory_md_path`` regardless and assert the block lands.
        """
        memory = tmp_path / "MEMORY.md"
        memory.write_text(
            "# Durable laws\n\nARCHIVE-DISABLED-MEMORY-MARKER\n", encoding="utf-8"
        )
        prompt = build_system_prompt(P1_PROFILE, memory_md_path=memory)
        assert "## Durable laws (MEMORY.md)" in prompt
        assert "ARCHIVE-DISABLED-MEMORY-MARKER" in prompt

    def test_repo_memory_md_loads_when_passed(self):
        """The bundled domain notes must reach the prompt from a checkout."""
        repo_root = Path(__file__).resolve().parents[2]
        memory_path = repo_root / "harness" / "DOMAIN.md"
        assert memory_path.is_file()
        prompt = build_system_prompt(P1_PROFILE, memory_md_path=memory_path)
        assert "## Durable laws (MEMORY.md)" in prompt
        # Key invariants that should be present in the hoisted MEMORY.md
        assert "NFP self-consistency" in prompt
        assert "JACOBIAN_75_TIMES_BAD" in prompt
        assert memory_path.read_text(encoding="utf-8").strip() in prompt
