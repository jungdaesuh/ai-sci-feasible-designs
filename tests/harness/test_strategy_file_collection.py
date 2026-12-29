"""Tests for the strategy-file collection helpers in :mod:`harness.types`.

Slice W1A of the Strategy Archive plan. Covers:

* :func:`collect_strategy_files` — sweep ``staging/strategies/*.md``.
* :func:`read_operator_family_sidecar` — per-candidate authoring SHA.

Both helpers are stateless utilities that the sandbox layer
(:mod:`harness.sandbox`) and the promote layer (:mod:`harness.promote`)
call to bridge in-memory artefacts into the cycle's persistent staging
dir for the archive sweep.
"""

from __future__ import annotations

from pathlib import Path

from harness.types import (
    collect_strategy_files,
    read_operator_family_sidecar,
)


# ---------------------------------------------------------------------------
# collect_strategy_files
# ---------------------------------------------------------------------------


class TestCollectStrategyFiles:
    def test_collect_strategy_files_returns_empty_when_no_dir(self, tmp_path: Path):
        """Absent ``strategies/`` directory is the normal cycle-with-no-archive
        case and must return an empty list (not raise)."""
        assert collect_strategy_files(tmp_path) == []

    def test_collect_strategy_files_returns_sorted_md_files(self, tmp_path: Path):
        """Markdown files are returned in deterministic filename order."""
        strategies = tmp_path / "strategies"
        strategies.mkdir()
        names = ["7a2f3b1c9d4e.md", "b099d7e1c3f4.md", "c9e14d3a8b22.md"]
        for name in reversed(names):
            (strategies / name).write_text("# rationale\n")

        collected = collect_strategy_files(tmp_path)

        assert [p.name for p in collected] == sorted(names)
        for path in collected:
            assert path.parent == strategies

    def test_collect_strategy_files_ignores_non_md_in_strategies_dir(
        self, tmp_path: Path
    ):
        """Only ``*.md`` files are returned; siblings of other extensions are
        ignored (they don't belong to the strategy authorship contract)."""
        strategies = tmp_path / "strategies"
        strategies.mkdir()
        (strategies / "7a2f3b1c9d4e.md").write_text("# md")
        (strategies / "notes.txt").write_text("plain text")
        (strategies / "README").write_text("no extension")
        (strategies / "boundary.json").write_text("{}")

        collected = collect_strategy_files(tmp_path)

        assert [p.name for p in collected] == ["7a2f3b1c9d4e.md"]


# ---------------------------------------------------------------------------
# read_operator_family_sidecar
# ---------------------------------------------------------------------------


class TestReadOperatorFamilySidecar:
    def test_read_operator_family_sidecar_returns_empty_when_missing(
        self, tmp_path: Path
    ):
        """An absent sidecar represents an untagged candidate and must
        return the empty string — never raise."""
        candidate = tmp_path / "candidate_0.json"
        candidate.write_text("{}")

        assert read_operator_family_sidecar(candidate) == ""

    def test_read_operator_family_sidecar_strips_whitespace(self, tmp_path: Path):
        """Trailing newline or whitespace from the agent's writer must not
        contaminate the SHA used to attribute the candidate."""
        candidate = tmp_path / "candidate_0.json"
        candidate.write_text("{}")
        sidecar = candidate.with_suffix(".operator_family")
        sidecar.write_text("  7a2f3b1c9d4e\n")

        assert read_operator_family_sidecar(candidate) == "7a2f3b1c9d4e"

    def test_read_operator_family_sidecar_reads_utf8(self, tmp_path: Path):
        """Sidecar contents are decoded as UTF-8 explicitly so platform
        defaults cannot corrupt non-ASCII summaries (defensive only against
        future free-form sidecars; current SHA values are ASCII)."""
        candidate = tmp_path / "candidate_0.json"
        candidate.write_text("{}")
        sidecar = candidate.with_suffix(".operator_family")
        sidecar.write_text("héllo-ω", encoding="utf-8")

        assert read_operator_family_sidecar(candidate) == "héllo-ω"
