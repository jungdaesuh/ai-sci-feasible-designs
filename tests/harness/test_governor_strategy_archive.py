"""Tests for ``harness.governor`` Strategy Archive wiring (W2).

Covers the cycle-0 helpers and the ``StrategyArchiveConfig`` invariants
introduced by W2 of ``STRATEGY_ARCHIVE_PLAN.md``:

  * :func:`transfer_priors_to_archive` — cross-run prior pickup
    filtered by ``constellaration_sha``, EMA + visits reset.
  * :func:`maybe_load_library` — config-gated ingestion of
    ``strategies/library/**/*.md``; ``INDEX.md`` skipped; idempotent.
  * :class:`StrategyArchiveConfig` — feature/resource controls and
    ``library_load_mode`` enum validation.
"""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from ai_scientist.memory.schema import configure_writable_connection, init_db
from ai_scientist.problem_profiles import get_problem_profile
from harness import governor, promote
from harness.cold_start import stage_cold_start_seeds
from harness.decision_client import FileClient
from harness.governor import (
    GovernorConfig,
    _build_leaf_spec,
    _prior_lessons_glob,
    import_priors_from_compatible_run_dbs,
    run_one_cycle,
    transfer_priors_to_archive,
)
from harness.observation import build_state_message
from harness.promote import maybe_load_library, publish_library_references
from harness.recorder import ensure_harness_table
from harness.strategy_config import StrategyArchiveConfig
from harness.tools import ToolCall, ToolContext, dispatch
from harness.types import CycleSnapshot

pytestmark = pytest.mark.usefixtures("pinned_seed_source")


def _open_fresh_db(tmp_path: Path) -> sqlite3.Connection:
    db_path = tmp_path / "wm.sqlite"
    init_db(db_path)
    conn = sqlite3.connect(str(db_path))
    configure_writable_connection(conn)
    conn.row_factory = sqlite3.Row
    ensure_harness_table(conn)
    return conn


def _insert_experiment(conn: sqlite3.Connection, sha: str) -> int:
    cur = conn.execute(
        """
        INSERT INTO experiments
            (started_at, config_json, git_sha, constellaration_sha, notes)
        VALUES ('2026-05-20T00:00:00Z', '{}', 'g', ?, NULL)
        """,
        (sha,),
    )
    eid = cur.lastrowid
    assert eid is not None
    return int(eid)


def _insert_strategy(
    conn: sqlite3.Connection,
    *,
    sha: str,
    experiment_id: int,
    summary: str = "summary",
    reward_ema: float | None = None,
    visits: int = 0,
    kind: str = "novel",
    provenance: str = "agent_authored",
) -> None:
    conn.execute(
        """
        INSERT INTO strategies
            (sha, experiment_id, summary, kind, provenance,
             reward_ema, surprise_ema, visits, created_at)
        VALUES (?, ?, ?, ?, ?, ?, NULL, ?, '2026-05-20T00:00:00Z')
        """,
        (sha, experiment_id, summary, kind, provenance, reward_ema, visits),
    )


def _create_source_archive_db(path: Path, *, constellaration_sha: str) -> None:
    init_db(path)
    conn = sqlite3.connect(str(path))
    configure_writable_connection(conn)
    try:
        eid = _insert_experiment(conn, sha=constellaration_sha)
        _insert_strategy(
            conn,
            sha="sourceparent",
            experiment_id=eid,
            summary="source parent",
            reward_ema=0.8,
            visits=7,
        )
        _insert_strategy(
            conn,
            sha="sourcechild1",
            experiment_id=eid,
            summary="source child",
            reward_ema=0.9,
            visits=3,
        )
        conn.execute(
            "UPDATE strategies SET surprise_ema = 0.25 WHERE sha = ?",
            ("sourcechild1",),
        )
        conn.execute(
            "INSERT INTO strategy_edges (parent_sha, child_sha) VALUES (?, ?)",
            ("sourceparent", "sourcechild1"),
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


def _create_duplicate_source_db(
    path: Path,
    *,
    constellaration_sha: str,
    summary_md: str | None,
) -> None:
    init_db(path)
    conn = sqlite3.connect(str(path))
    configure_writable_connection(conn)
    try:
        eid = _insert_experiment(conn, sha=constellaration_sha)
        _insert_strategy(
            conn,
            sha="same001",
            experiment_id=eid,
            summary="same content strategy",
            reward_ema=0.5,
            visits=2,
        )
        if summary_md is not None:
            conn.execute(
                """
                UPDATE strategies
                SET summary_md = ?,
                    summary_evidence_version = 1,
                    summary_at_version = 1
                WHERE sha = 'same001'
                """,
                (summary_md,),
            )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


class TestTransferPriorsToArchive:
    """W0's schema makes ``strategies.sha`` the PRIMARY KEY: strategies
    are globally unique by content+relpath SHA, not per-experiment.
    The state-block SQL already pulls every compatible-SHA strategy
    via its ``WHERE s.experiment_id IN (SELECT id FROM experiments
    WHERE constellaration_sha = ?)`` filter — so "transfer" in the
    plan's §6.9(a) sense is structurally a no-op for INSERT. This
    function instead re-stamps compatible prior rows' provenance to
    ``transferred_from_exp_<N>`` so the agent + the audit trail can
    distinguish them. The original visits/EMAs are preserved (wiping
    them would destroy data the agent depends on)."""

    def test_only_pulls_compatible_sha(self, tmp_path):
        """Top-K transfer is filtered by ``constellaration_sha``."""
        conn = _open_fresh_db(tmp_path)
        try:
            current_eid = _insert_experiment(conn, sha="cs-main")
            prior_compat_eid = _insert_experiment(conn, sha="cs-main")
            prior_incompat_eid = _insert_experiment(conn, sha="cs-other")
            _insert_strategy(
                conn,
                sha="goodmatch01",
                experiment_id=prior_compat_eid,
                summary="compatible prior",
                reward_ema=0.8,
                visits=10,
            )
            _insert_strategy(
                conn,
                sha="wrongoracle1",
                experiment_id=prior_incompat_eid,
                summary="incompatible prior",
                reward_ema=0.9,
                visits=15,
            )
            conn.commit()

            transferred = transfer_priors_to_archive(
                conn,
                current_experiment_id=current_eid,
                constellaration_sha="cs-main",
                k=8,
            )
            conn.commit()

            assert transferred == ("goodmatch01",)
            # Re-stamping leaves the row in its original experiment;
            # provenance change is the only side-effect.
            row = conn.execute(
                "SELECT experiment_id, provenance FROM strategies WHERE sha = ?",
                ("goodmatch01",),
            ).fetchone()
            assert row["experiment_id"] == prior_compat_eid
            assert row["provenance"] == f"transferred_from_exp_{prior_compat_eid}"
            # Incompatible-SHA prior is untouched.
            row2 = conn.execute(
                "SELECT provenance FROM strategies WHERE sha = ?",
                ("wrongoracle1",),
            ).fetchone()
            assert row2["provenance"] == "agent_authored"
        finally:
            conn.close()


class TestImportPriorsFromCompatibleRunDbs:
    @pytest.mark.parametrize("limit", [None, 0, 1])
    def test_source_scan_excludes_active_and_incomplete_databases(
        self, tmp_path, limit
    ):
        with closing(_open_fresh_db(tmp_path)) as local:
            _insert_experiment(local, sha="cs-main")
            local.commit()
            (tmp_path / "empty.sqlite").touch()
            _create_source_archive_db(
                tmp_path / "prior.sqlite", constellaration_sha="cs-main"
            )
            _create_source_archive_db(
                tmp_path / "other.sqlite", constellaration_sha="other"
            )
            result = import_priors_from_compatible_run_dbs(
                local, str(tmp_path / "*.sqlite"), "cs-main", k=limit
            )
            assert result.compatible_source_experiments == 1
            assert result.strategies == (2 if limit is None else limit)
            assert result.edges == (1 if limit is None else 0)
            assert [
                row[0]
                for row in local.execute("SELECT sha FROM strategies ORDER BY sha")
            ] == ["sourcechild1", "sourceparent"][:limit]

    def test_import_remaps_colliding_experiment_ids_and_edges(self, tmp_path):
        local = _open_fresh_db(tmp_path)
        try:
            current_eid = _insert_experiment(local, sha="cs-main")
            source_path = tmp_path / "source" / "wm.sqlite"
            _create_source_archive_db(source_path, constellaration_sha="cs-main")

            result = import_priors_from_compatible_run_dbs(
                local,
                str(source_path),
                "cs-main",
            )
            local.commit()

            assert result.strategies == 2
            assert result.edges == 1
            assert result.compatible_source_experiments == 1
            mapped = local.execute(
                "SELECT source_experiment_id, local_experiment_id "
                "FROM imported_run_experiments"
            ).fetchone()
            assert mapped["source_experiment_id"] == 1
            assert mapped["local_experiment_id"] != current_eid
            child = local.execute(
                "SELECT experiment_id, reward_ema, surprise_ema, visits "
                "FROM strategies WHERE sha = 'sourcechild1'"
            ).fetchone()
            assert child["experiment_id"] == mapped["local_experiment_id"]
            assert child["reward_ema"] == 0.9
            assert child["surprise_ema"] == 0.25
            assert child["visits"] == 3
            edge_count = local.execute(
                "SELECT COUNT(*) FROM strategy_edges "
                "WHERE parent_sha = 'sourceparent' AND child_sha = 'sourcechild1'"
            ).fetchone()[0]
            assert edge_count == 1
        finally:
            local.close()

    def test_import_is_idempotent_across_duplicate_relaunch_and_moved_path(
        self, tmp_path
    ):
        local = _open_fresh_db(tmp_path)
        try:
            _insert_experiment(local, sha="cs-main")
            source_path = tmp_path / "source" / "wm.sqlite"
            moved_path = tmp_path / "moved" / "wm.sqlite"
            _create_source_archive_db(source_path, constellaration_sha="cs-main")
            moved_path.parent.mkdir()
            shutil.copy2(source_path, moved_path)

            first = import_priors_from_compatible_run_dbs(
                local,
                str(source_path),
                "cs-main",
            )
            second = import_priors_from_compatible_run_dbs(
                local,
                str(moved_path),
                "cs-main",
            )
            local.commit()

            assert first.strategies == 2
            assert first.edges == 1
            assert second.strategies == 0
            assert second.edges == 0
            assert (
                local.execute(
                    "SELECT COUNT(*) FROM imported_run_experiments"
                ).fetchone()[0]
                == 1
            )
            mapped = local.execute(
                "SELECT source_db_path_last_seen FROM imported_run_experiments"
            ).fetchone()
            assert mapped["source_db_path_last_seen"] == str(moved_path.resolve())
        finally:
            local.close()

    def test_sha_mismatch_imports_zero_rows(self, tmp_path):
        local = _open_fresh_db(tmp_path)
        try:
            _insert_experiment(local, sha="cs-main")
            source_path = tmp_path / "source" / "wm.sqlite"
            _create_source_archive_db(source_path, constellaration_sha="cs-other")

            result = import_priors_from_compatible_run_dbs(
                local,
                str(source_path),
                "cs-main",
            )
            local.commit()

            assert result.strategies == 0
            assert result.edges == 0
            assert result.compatible_source_experiments == 0
            assert local.execute("SELECT COUNT(*) FROM strategies").fetchone()[0] == 0
        finally:
            local.close()

    def test_import_can_be_bounded_to_rewarded_top_k(self, tmp_path):
        local = _open_fresh_db(tmp_path)
        try:
            _insert_experiment(local, sha="cs-main")
            source_path = tmp_path / "source" / "wm.sqlite"
            _create_source_archive_db(source_path, constellaration_sha="cs-main")
            source = sqlite3.connect(source_path)
            source.row_factory = sqlite3.Row
            configure_writable_connection(source)
            try:
                eid = source.execute(
                    "SELECT id FROM experiments WHERE constellaration_sha = 'cs-main'"
                ).fetchone()["id"]
                _insert_strategy(
                    source,
                    sha="unrewarded0",
                    experiment_id=int(eid),
                    summary="unrewarded prior",
                    reward_ema=None,
                    visits=100,
                )
                source.commit()
                source.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                source.close()

            result = import_priors_from_compatible_run_dbs(
                local,
                str(source_path),
                "cs-main",
                k=1,
            )
            local.commit()

            rows = local.execute("SELECT sha FROM strategies ORDER BY sha").fetchall()
            assert result.strategies == 1
            assert [row["sha"] for row in rows] == ["sourcechild1"]
        finally:
            local.close()

    def test_import_k_is_global_across_source_runs(self, tmp_path):
        local = _open_fresh_db(tmp_path)
        try:
            _insert_experiment(local, sha="cs-main")
            source_a = tmp_path / "a_source" / "wm.sqlite"
            source_b = tmp_path / "b_source" / "wm.sqlite"
            _create_source_archive_db(source_a, constellaration_sha="cs-main")
            _create_source_archive_db(source_b, constellaration_sha="cs-main")
            source = sqlite3.connect(source_b)
            source.row_factory = sqlite3.Row
            configure_writable_connection(source)
            try:
                eid = source.execute(
                    "SELECT id FROM experiments WHERE constellaration_sha = 'cs-main'"
                ).fetchone()["id"]
                _insert_strategy(
                    source,
                    sha="globaltop01",
                    experiment_id=int(eid),
                    summary="global top prior",
                    reward_ema=0.95,
                    visits=1,
                )
                source.commit()
                source.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                source.close()

            result = import_priors_from_compatible_run_dbs(
                local,
                str(tmp_path / "*" / "wm.sqlite"),
                "cs-main",
                k=1,
            )
            local.commit()

            rows = local.execute("SELECT sha FROM strategies ORDER BY sha").fetchall()
            assert result.compatible_source_experiments == 2
            assert result.strategies == 1
            assert [row["sha"] for row in rows] == ["globaltop01"]
        finally:
            local.close()

    def test_imported_strategies_render_and_can_be_transferred(self, tmp_path):
        local = _open_fresh_db(tmp_path)
        try:
            current_eid = _insert_experiment(local, sha="cs-main")
            source_path = tmp_path / "source" / "wm.sqlite"
            _create_source_archive_db(source_path, constellaration_sha="cs-main")
            import_priors_from_compatible_run_dbs(local, str(source_path), "cs-main")
            transferred = transfer_priors_to_archive(local, current_eid, "cs-main")
            local.commit()

            assert transferred == ("sourcechild1", "sourceparent")
            msg = build_state_message(
                cycle_id=0,
                snapshot=CycleSnapshot(
                    frontier_value=None,
                    pending_count=0,
                    running_count=0,
                    done_count=0,
                    best_feasibility=None,
                    feasible_count=0,
                ),
                run_dir=tmp_path / "run",
                staging_dir=tmp_path / "run" / "cycle_0000_staging",
                candidates_emitted=0,
                seeds_available=False,
                profile=get_problem_profile("p1"),
                experiment_id=current_eid,
                conn=local,
                constellaration_sha="cs-main",
            )
            assert "sourcechild1" in msg
            assert "sourceparent" in msg
            provenance = local.execute(
                "SELECT provenance FROM strategies WHERE sha = 'sourcechild1'"
            ).fetchone()["provenance"]
            assert provenance.startswith("transferred_from_exp_")
        finally:
            local.close()

    def test_import_indexes_existing_summary_md_for_archive_search(self, tmp_path):
        local = _open_fresh_db(tmp_path)
        try:
            _insert_experiment(local, sha="cs-main")
            source_path = tmp_path / "source" / "wm.sqlite"
            _create_source_archive_db(source_path, constellaration_sha="cs-main")
            source = sqlite3.connect(source_path)
            source.row_factory = sqlite3.Row
            configure_writable_connection(source)
            try:
                source.execute(
                    """
                    UPDATE strategies
                    SET summary_md = ?,
                        summary_evidence_version = 1,
                        summary_at_version = 1
                    WHERE sha = 'sourcechild1'
                    """,
                    (
                        "[strategy:sourcechild1] candidates=1 visits=3 "
                        "compact imported prior summary",
                    ),
                )
                source.commit()
                source.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                source.close()

            import_priors_from_compatible_run_dbs(local, str(source_path), "cs-main")
            local.commit()
            ctx = ToolContext(
                run_dir=tmp_path / "run",
                staging_dir=tmp_path / "run" / "staging",
                db_path=Path(local.execute("PRAGMA database_list").fetchone()[2]),
                constellaration_sha="cs-main",
            )

            result = dispatch(
                ToolCall(
                    id="c-test",
                    name="search_archive",
                    args={"query": "compact", "k": 5},
                ),
                ctx,
            )

            assert result.ok
            assert "sourcechild1" in result.payload["markdown"]
        finally:
            local.close()

    def test_duplicate_import_backfills_missing_summary_md_for_search(self, tmp_path):
        local = _open_fresh_db(tmp_path)
        try:
            _insert_experiment(local, sha="cs-main")
            old_source = tmp_path / "a_old" / "wm.sqlite"
            new_source = tmp_path / "b_new" / "wm.sqlite"
            _create_duplicate_source_db(
                old_source,
                constellaration_sha="cs-main",
                summary_md=None,
            )
            _create_duplicate_source_db(
                new_source,
                constellaration_sha="cs-main",
                summary_md="[strategy:same001] compact duplicate prior summary",
            )

            result = import_priors_from_compatible_run_dbs(
                local,
                str(tmp_path / "*" / "wm.sqlite"),
                "cs-main",
            )
            local.commit()
            ctx = ToolContext(
                run_dir=tmp_path / "run",
                staging_dir=tmp_path / "run" / "staging",
                db_path=Path(local.execute("PRAGMA database_list").fetchone()[2]),
                constellaration_sha="cs-main",
            )
            search = dispatch(
                ToolCall(
                    id="c-test",
                    name="search_archive",
                    args={"query": "compact", "k": 5},
                ),
                ctx,
            )

            assert result.strategies == 1
            row = local.execute(
                "SELECT summary_md FROM strategies WHERE sha = 'same001'"
            ).fetchone()
            assert row["summary_md"] == (
                "[strategy:same001] compact duplicate prior summary"
            )
            assert search.ok
            assert "same001" in search.payload["markdown"]
        finally:
            local.close()

    def test_preserves_visits_and_emas(self, tmp_path):
        """Transfer must NOT zero ``visits`` or NULL the EMAs.

        Under W0's content-addressable schema a strategy has one
        canonical row across all runs. Wiping its measurements would
        destroy real data the agent + any future cross-run analysis
        depends on. The "fresh statistics" language in plan §6.9(a)
        assumed a (sha, experiment_id) composite-PK schema that W0
        rejected for content-addressable simplicity (W0 commit a6e35e4).
        """
        conn = _open_fresh_db(tmp_path)
        try:
            current_eid = _insert_experiment(conn, sha="cs-main")
            prior_eid = _insert_experiment(conn, sha="cs-main")
            _insert_strategy(
                conn,
                sha="transferme1",
                experiment_id=prior_eid,
                reward_ema=0.75,
                visits=20,
            )
            conn.execute(
                "UPDATE strategies SET surprise_ema = 0.42 WHERE sha = ?",
                ("transferme1",),
            )
            conn.commit()

            transferred = transfer_priors_to_archive(
                conn,
                current_experiment_id=current_eid,
                constellaration_sha="cs-main",
                k=8,
            )
            conn.commit()

            assert transferred == ("transferme1",)
            row = conn.execute(
                "SELECT visits, reward_ema, surprise_ema, provenance "
                "FROM strategies WHERE sha = ?",
                ("transferme1",),
            ).fetchone()
            assert row["visits"] == 20
            assert row["reward_ema"] == 0.75
            assert row["surprise_ema"] == 0.42
            assert row["provenance"] == f"transferred_from_exp_{prior_eid}"
        finally:
            conn.close()

    def test_skips_strategies_with_null_reward(self, tmp_path):
        """Plan §6.9(a): only candidates with proven measurements transfer."""
        conn = _open_fresh_db(tmp_path)
        try:
            current_eid = _insert_experiment(conn, sha="cs-main")
            prior_eid = _insert_experiment(conn, sha="cs-main")
            _insert_strategy(
                conn,
                sha="unobserved1",
                experiment_id=prior_eid,
                reward_ema=None,
                visits=0,
            )
            _insert_strategy(
                conn,
                sha="observed001",
                experiment_id=prior_eid,
                reward_ema=0.5,
                visits=5,
            )
            conn.commit()
            transferred = transfer_priors_to_archive(conn, current_eid, "cs-main", k=8)
            conn.commit()
            assert transferred == ("observed001",)
        finally:
            conn.close()

    def test_transfer_priors_succeeds_for_negative_reward_p1_case(self, tmp_path):
        """C3 fix: P1's ``objective_value = -max_elongation`` is always
        negative under the optimizer-sign convention; the filter is
        ``IS NOT NULL``, NOT ``>= 0``, so negative-reward strategies
        still transfer. A regression that re-introduces a sign-based
        floor would silently drop every P1 prior."""
        conn = _open_fresh_db(tmp_path)
        try:
            current_eid = _insert_experiment(conn, sha="cs-main")
            prior_eid = _insert_experiment(conn, sha="cs-main")
            _insert_strategy(
                conn,
                sha="p1negstrat0",
                experiment_id=prior_eid,
                # P1's stored objective_value is -max_elongation, so the
                # best P1 strategies have reward_ema strictly below 0.
                reward_ema=-2.1,
                visits=4,
            )
            conn.commit()

            transferred = transfer_priors_to_archive(
                conn,
                current_experiment_id=current_eid,
                constellaration_sha="cs-main",
                k=8,
            )
            conn.commit()

            assert transferred == ("p1negstrat0",)
            row = conn.execute(
                "SELECT provenance, reward_ema FROM strategies WHERE sha = ?",
                ("p1negstrat0",),
            ).fetchone()
            assert row["provenance"] == f"transferred_from_exp_{prior_eid}"
            # Reward preserved exactly — no clamping.
            assert row["reward_ema"] == -2.1
        finally:
            conn.close()

    def test_idempotent_on_rerun(self, tmp_path):
        """Re-running on the same DB MUST not error or re-stamp again.

        After the first call re-stamps provenance to
        ``transferred_from_exp_<N>``, the second call's WHERE clause
        ``provenance NOT LIKE 'transferred_from_exp_%'`` excludes it →
        empty return.
        """
        conn = _open_fresh_db(tmp_path)
        try:
            current_eid = _insert_experiment(conn, sha="cs-main")
            prior_eid = _insert_experiment(conn, sha="cs-main")
            _insert_strategy(
                conn,
                sha="idempotent1",
                experiment_id=prior_eid,
                reward_ema=0.5,
                visits=5,
            )
            conn.commit()

            first = transfer_priors_to_archive(conn, current_eid, "cs-main", k=8)
            conn.commit()
            second = transfer_priors_to_archive(conn, current_eid, "cs-main", k=8)
            conn.commit()

            assert first == ("idempotent1",)
            assert second == ()
            row = conn.execute(
                "SELECT provenance FROM strategies WHERE sha = ?",
                ("idempotent1",),
            ).fetchone()
            assert row["provenance"] == f"transferred_from_exp_{prior_eid}"
        finally:
            conn.close()

    def test_k_zero_is_no_op(self, tmp_path):
        """k=0 short-circuits — zero queries against the DB."""
        conn = _open_fresh_db(tmp_path)
        try:
            current_eid = _insert_experiment(conn, sha="cs-main")
            prior_eid = _insert_experiment(conn, sha="cs-main")
            _insert_strategy(
                conn,
                sha="anything001",
                experiment_id=prior_eid,
                reward_ema=0.9,
                visits=1,
            )
            conn.commit()
            transferred = transfer_priors_to_archive(conn, current_eid, "cs-main", k=0)
            assert transferred == ()
        finally:
            conn.close()


def _write_library_entry(
    library_root: Path,
    relpath: str,
    summary: str,
    body: str = "# rationale body",
) -> Path:
    path = library_root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'---\nsummary: "{summary}"\nparents: []\nkind: "library"\n---\n{body}\n',
        encoding="utf-8",
    )
    return path


class TestMaybeLoadLibrary:
    def test_no_op_when_mode_off(self, tmp_path):
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            library_root = tmp_path / "strategies" / "library"
            _write_library_entry(
                library_root, "generation/rotating_ellipse.md", "ellipse"
            )
            inserted = maybe_load_library(conn, eid, "off", repo_root=tmp_path)
            conn.commit()
            assert inserted == ()
            assert conn.execute("SELECT COUNT(*) FROM strategies").fetchone()[0] == 0
        finally:
            conn.close()

    def test_no_op_when_mode_reference_only(self, tmp_path):
        """Default ``reference_only`` mode does NOT bias the archive.

        Per plan §10 / §18: hand-authored opinions stay discoverable
        via ``read_file`` but never auto-load into the active archive.
        """
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            library_root = tmp_path / "strategies" / "library"
            _write_library_entry(
                library_root, "generation/rotating_ellipse.md", "ellipse"
            )
            inserted = maybe_load_library(
                conn, eid, "reference_only", repo_root=tmp_path
            )
            conn.commit()
            assert inserted == ()
            assert conn.execute("SELECT COUNT(*) FROM strategies").fetchone()[0] == 0
        finally:
            conn.close()

    def test_ingests_when_mode_active(self, tmp_path):
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            library_root = tmp_path / "strategies" / "library"
            _write_library_entry(
                library_root, "generation/ellipse.md", "ellipse summary"
            )
            _write_library_entry(
                library_root, "refinement/scipy_nm.md", "scipy NM refine"
            )
            inserted = maybe_load_library(conn, eid, "active", repo_root=tmp_path)
            conn.commit()
            assert len(inserted) == 2
            rows = conn.execute(
                "SELECT sha, kind, provenance FROM strategies WHERE experiment_id = ?",
                (eid,),
            ).fetchall()
            assert len(rows) == 2
            for row in rows:
                assert row["kind"] == "library"
                assert row["provenance"] == "hand_authored"
        finally:
            conn.close()

    def test_skips_INDEX_md(self, tmp_path):
        """``INDEX.md`` at any depth is a human-facing table of contents.

        It is NOT a strategy entry and must not be ingested even when
        mode is "active".
        """
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            library_root = tmp_path / "strategies" / "library"
            # Top-level INDEX.md
            (library_root).mkdir(parents=True, exist_ok=True)
            (library_root / "INDEX.md").write_text(
                '---\nsummary: "toc"\nparents: []\n---\n# index\n',
                encoding="utf-8",
            )
            # Subdirectory INDEX.md
            _write_library_entry(library_root, "generation/INDEX.md", "subindex")
            # Real entry
            _write_library_entry(
                library_root, "generation/rotating_ellipse.md", "ellipse"
            )
            inserted = maybe_load_library(conn, eid, "active", repo_root=tmp_path)
            conn.commit()
            assert len(inserted) == 1
            summaries = [
                r["summary"]
                for r in conn.execute(
                    "SELECT summary FROM strategies WHERE experiment_id = ?",
                    (eid,),
                ).fetchall()
            ]
            assert "toc" not in summaries
            assert "subindex" not in summaries
            assert "ellipse" in summaries
        finally:
            conn.close()

    def test_idempotent_on_rerun(self, tmp_path):
        conn = _open_fresh_db(tmp_path)
        try:
            eid = _insert_experiment(conn, sha="cs-main")
            library_root = tmp_path / "strategies" / "library"
            _write_library_entry(
                library_root, "generation/ellipse.md", "ellipse summary"
            )
            first = maybe_load_library(conn, eid, "active", repo_root=tmp_path)
            conn.commit()
            second = maybe_load_library(conn, eid, "active", repo_root=tmp_path)
            conn.commit()
            assert len(first) == 1
            assert second == ()
            assert conn.execute("SELECT COUNT(*) FROM strategies").fetchone()[0] == 1
        finally:
            conn.close()


@pytest.mark.parametrize("lineages", [1, 2])
@pytest.mark.parametrize("cycle_id", [0, 7])
@pytest.mark.parametrize(
    "mode,archive_enabled",
    [
        ("off", True),
        ("reference_only", True),
        ("active", True),
        pytest.param("active", False, id="disabled-active"),
    ],
)
def test_cycle_publishes_reference_files_without_changing_archive_mode(
    tmp_path, monkeypatch, lineages, cycle_id, mode, archive_enabled
):
    """Read the advertised index and its linked recipe through real file tools.

    Separate roots reproduce the production failure; actual serial/parallel
    cycles establish that resumed runs prepare references before dispatch.
    """
    repo_root = tmp_path / "repo"
    source_library = Path(__file__).resolve().parents[2] / "strategies" / "library"
    shutil.copytree(source_library, repo_root / "strategies" / "library")
    index_text = (source_library / "INDEX.md").read_text(encoding="utf-8")
    recipe_relative = "generation/rotating_ellipse_compact.md"
    recipe_text = (source_library / recipe_relative).read_text(encoding="utf-8")
    assert f"(./{recipe_relative})" in index_text
    run_dir = tmp_path / "run"
    stage_cold_start_seeds(run_dir, "p1")
    decision_file = tmp_path / "decision.txt"
    decision_file.write_text(
        '```tool_call\n{"name":"done","args":{"reason":"reference test"}}\n```',
        encoding="utf-8",
    )
    conn = _open_fresh_db(tmp_path)
    try:
        eid = _insert_experiment(conn, sha="cs-main")
        conn.commit()
        config = GovernorConfig(
            problem="p1",
            db_path=tmp_path / "wm.sqlite",
            experiment_id=eid,
            run_dir=run_dir,
            repo_root=repo_root,
            decision_client=FileClient(decision_file),
            workers=0,
            strategy_archive=StrategyArchiveConfig(
                enabled=archive_enabled,
                library_load_mode=mode,
                parallel_lineages_k=lineages,
            ),
        )
        ctx = ToolContext(
            run_dir=run_dir,
            staging_dir=run_dir / "staging",
            db_path=config.db_path,
        )
        dispatch_boundary = (
            "_run_parallel_lineage_cycle"
            if archive_enabled and lineages > 1
            else "run_cycle"
        )
        original_dispatch = getattr(governor, dispatch_boundary)

        def dispatch_with_prepared_references(*args, **kwargs):
            before_dispatch = dispatch(
                ToolCall("index", "read_file", {"path": "strategies/library/INDEX.md"}),
                ctx,
            )
            if not archive_enabled:
                prompt = args[0].messages[0]["content"]
                assert "Reference library" not in prompt
                assert "strategies/library/" not in prompt
                assert "Active mode registers library entries" not in prompt
                assert "Reference-only mode" not in prompt
            if not archive_enabled or mode == "off":
                assert not before_dispatch.ok
            else:
                assert before_dispatch.ok, before_dispatch.payload
                assert before_dispatch.payload["text"] == index_text
            return original_dispatch(*args, **kwargs)

        monkeypatch.setattr(
            governor, dispatch_boundary, dispatch_with_prepared_references
        )
        outcome = run_one_cycle(
            config, conn, get_problem_profile("p1"), cycle_id, "cs-main"
        )
        assert outcome.error_type is None
        index_result = dispatch(
            ToolCall("index", "read_file", {"path": "strategies/library/INDEX.md"}), ctx
        )
        listing = dispatch(
            ToolCall("listing", "list_files", {"glob": "strategies/library/**/*.md"}),
            ctx,
        )
        assert listing.ok
        if not archive_enabled or mode == "off":
            assert not index_result.ok
            assert listing.payload["paths"] == []
        else:
            assert index_result.ok, index_result.payload
            assert index_result.payload["text"] == index_text
            recipe_result = dispatch(
                ToolCall(
                    "recipe",
                    "read_file",
                    {"path": f"strategies/library/{recipe_relative}"},
                ),
                ctx,
            )
            assert recipe_result.ok, recipe_result.payload
            assert recipe_result.payload["text"] == recipe_text
            assert f"strategies/library/{recipe_relative}" in listing.payload["paths"]
            assert "strategies/library/INDEX.md" in listing.payload["paths"]
        archive_rows = conn.execute(
            "SELECT COALESCE(content_sha, sha) AS identity, kind, provenance FROM strategies"
        ).fetchall()
        if archive_enabled and mode == "active" and cycle_id == 0:
            expected = {
                promote.compute_strategy_sha(path.read_text(encoding="utf-8"))
                for path in source_library.rglob("*.md")
                if path.name != "INDEX.md"
            }
            assert expected
            assert sorted(row["identity"] for row in archive_rows) == sorted(expected)
            assert {(row["kind"], row["provenance"]) for row in archive_rows} == {
                ("library", "hand_authored")
            }
        else:
            assert archive_rows == []
    finally:
        conn.close()


REFERENCE_PUBLICATION_IO_PROBE = """\
import resource
import signal
import sys
from pathlib import Path
from harness.promote import publish_library_references

case, case_root = sys.argv[1], Path(sys.argv[2])
repo_root, run_dir = case_root / "repo", case_root / "run"
source = repo_root / "strategies/library/INDEX.md"
source.parent.mkdir(parents=True)
source.write_bytes(b"complete reference index\\n")
destination = run_dir / "strategies/library/INDEX.md"

if case == "source_read":
    source.chmod(0)
    try:
        publish_library_references(repo_root, run_dir, "reference_only")
    except PermissionError:
        pass
    else:
        raise AssertionError("kernel read-permission fault did not occur")
    finally:
        source.chmod(0o600)
else:
    previous_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (8, previous_limit[1]))
    try:
        publish_library_references(repo_root, run_dir, "reference_only")
    except OSError:
        pass
    else:
        raise AssertionError("kernel write-limit fault did not occur")
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, previous_limit)

assert not destination.exists(), "failed copy must not publish a final snapshot"
assert list(destination.parent.iterdir()) == [], "owned temporary copy was not cleaned"
publish_library_references(repo_root, run_dir, "reference_only")
assert destination.read_bytes() == source.read_bytes(), "healthy retry did not recover"
"""


@pytest.mark.parametrize("failure_kind", ["source_read", "partial_write"])
def test_reference_publication_recovers_from_real_io_failures(
    tmp_path: Path, failure_kind: str
) -> None:
    """Exercise unprivileged kernel IO faults in an isolated child process."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            REFERENCE_PUBLICATION_IO_PROBE,
            failure_kind,
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_reference_publication_preserves_a_creation_race_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = tmp_path / "repo"
    source = repo_root / "strategies/library/INDEX.md"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"complete source")
    run_dir = tmp_path / "run"
    destination = run_dir / "strategies/library/INDEX.md"
    link = promote.os.link

    def publish_winner(temporary: str, final: Path) -> None:
        assert not final.exists()
        assert Path(temporary).read_bytes() == source.read_bytes()
        final.write_bytes(b"existing snapshot wins")
        link(temporary, final)

    monkeypatch.setattr(promote.os, "link", publish_winner)
    publish_library_references(repo_root, run_dir, "reference_only")
    assert destination.read_bytes() == b"existing snapshot wins"
    assert list(destination.parent.iterdir()) == [destination]


def test_reference_publication_preserves_snapshots_and_excludes_symlink_escapes(
    tmp_path,
):
    repo_root = tmp_path / "repo"
    library_root = repo_root / "strategies" / "library"
    library_root.mkdir(parents=True)
    (library_root / "INDEX.md").write_text("initial index", encoding="utf-8")
    (library_root / "not_markdown.json").write_text("{}", encoding="utf-8")
    outside_library = repo_root / "outside.md"
    outside_library.write_text("outside library", encoding="utf-8")
    (library_root / "escaped.md").symlink_to(outside_library)
    run_dir = tmp_path / "run"
    publish_library_references(repo_root, run_dir, "reference_only")
    (library_root / "INDEX.md").write_text("changed index", encoding="utf-8")
    publish_library_references(repo_root, run_dir, "reference_only")
    assert (run_dir / "strategies" / "library" / "INDEX.md").read_text() == (
        "initial index"
    )
    assert not (run_dir / "strategies" / "library" / "escaped.md").exists()
    assert not (run_dir / "strategies" / "library" / "not_markdown.json").exists()

    outside_run = tmp_path / "outside_run"
    outside_run.mkdir()
    escaped_run = tmp_path / "escaped_run"
    escaped_run.mkdir()
    (escaped_run / "strategies").symlink_to(outside_run, target_is_directory=True)
    publish_library_references(repo_root, escaped_run, "reference_only")
    assert list(outside_run.iterdir()) == []


def test_reference_publication_preserves_existing_destination_symlinks(tmp_path):
    repo_root = tmp_path / "repo"
    library_root = repo_root / "strategies" / "library"
    library_root.mkdir(parents=True)
    (library_root / "INDEX.md").write_text("new index", encoding="utf-8")
    run_dir = tmp_path / "run"
    snapshot_root = run_dir / "strategies" / "library"
    snapshot_root.mkdir(parents=True)
    missing_target = tmp_path / "never_created.md"
    (snapshot_root / "INDEX.md").symlink_to(missing_target)
    publish_library_references(repo_root, run_dir, "reference_only")
    assert (snapshot_root / "INDEX.md").is_symlink()
    assert not missing_target.exists()


def test_missing_reference_library_leaves_run_unchanged(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    publish_library_references(tmp_path / "missing_repo", run_dir, "reference_only")
    assert list(run_dir.iterdir()) == []


class TestStrategyArchiveConfig:
    def test_unspecified_search_policy_is_resolved_by_the_governor(self):
        assert StrategyArchiveConfig().p1_search_policy is None
        for policy in ("archive", "candidate", "candidate-no-surprise"):
            assert (
                StrategyArchiveConfig(p1_search_policy=policy).p1_search_policy
                == policy
            )
        with pytest.raises(ValueError, match="p1_search_policy"):
            invalid = StrategyArchiveConfig()
            object.__setattr__(invalid, "p1_search_policy", "unknown")
            invalid.__post_init__()

    @pytest.mark.parametrize("policy", ["candidate", "candidate-no-surprise"])
    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"enabled": False}, "archive enabled"),
            ({"max_candidates_per_cycle_per_lineage": 0}, "positive candidate cap"),
        ],
    )
    def test_candidate_arm_rejects_incompatible_controls(
        self, policy, overrides, message
    ):
        with pytest.raises(ValueError, match=message):
            StrategyArchiveConfig(p1_search_policy=policy, **overrides)

    def test_rejects_invalid_library_mode(self):
        with pytest.raises(ValueError, match="library_load_mode"):
            StrategyArchiveConfig(library_load_mode="bogus")  # type: ignore[arg-type]

    def test_accepts_valid_modes(self):
        for mode in ("off", "reference_only", "active"):
            cfg = StrategyArchiveConfig(library_load_mode=mode)
            assert cfg.library_load_mode == mode

    def test_prior_channel_defaults_to_lessons_and_validates(self):
        assert StrategyArchiveConfig().prior_channel == "lessons"
        for channel in ("lessons", "strategies", "both"):
            cfg = StrategyArchiveConfig(prior_channel=channel)
            assert cfg.prior_channel == channel
        with pytest.raises(ValueError, match="prior_channel"):
            invalid = StrategyArchiveConfig()
            object.__setattr__(invalid, "prior_channel", "raw")
            invalid.__post_init__()

    def test_prior_channel_controls_prior_lesson_glob_for_leaf_state(self, tmp_path):
        script_path = tmp_path / "proposal.py"
        script_path.write_text("print('proposal')\n")
        config = GovernorConfig(
            problem="p1",
            db_path=tmp_path / "wm.sqlite",
            experiment_id=1,
            run_dir=tmp_path / "run",
            decision_client=FileClient(script_path),
            strategy_archive=StrategyArchiveConfig(prior_channel="strategies"),
            prior_runs_glob=str(tmp_path / "runs" / "*" / "wm.sqlite"),
        )

        spec = _build_leaf_spec(
            config,
            cycle_id=0,
            constellaration_sha="cs-main",
            lineage_id=0,
            lineage_count=1,
            parent_strategy_sha="root",
        )

        assert _prior_lessons_glob(config) is None
        assert spec.prior_runs_glob is None

    def test_build_leaf_spec_threads_max_turns(self, tmp_path):
        script_path = tmp_path / "proposal.py"
        script_path.write_text("print('proposal')\n")
        config = GovernorConfig(
            problem="p1",
            db_path=tmp_path / "wm.sqlite",
            experiment_id=1,
            run_dir=tmp_path / "run",
            decision_client=FileClient(script_path),
            max_turns=60,
        )

        spec = _build_leaf_spec(
            config,
            cycle_id=0,
            constellaration_sha="cs-main",
            lineage_id=0,
            lineage_count=1,
            parent_strategy_sha="root",
        )

        assert spec.max_turns == 60

    def test_default_is_enabled_reference_only(self):
        cfg = StrategyArchiveConfig()
        assert cfg.enabled is True
        assert cfg.library_load_mode == "reference_only"
        assert cfg.promote_strategies_post_cycle is True

    def test_leaf_timeout_must_be_positive_finite(self):
        for value in (0.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="leaf_timeout_sec"):
                StrategyArchiveConfig(leaf_timeout_sec=value)

    def test_llm_max_concurrency_must_be_positive(self):
        with pytest.raises(ValueError, match="llm_max_concurrency"):
            StrategyArchiveConfig(llm_max_concurrency=0)

    @pytest.mark.parametrize("value", (1.5, float("nan"), True))
    def test_llm_max_concurrency_must_be_integer(self, value):
        with pytest.raises(ValueError, match="llm_max_concurrency"):
            StrategyArchiveConfig(llm_max_concurrency=value)

    def test_eval_probe_defaults(self):
        cfg = StrategyArchiveConfig()
        assert cfg.eval_probe_enabled is True
        assert cfg.eval_probe_max_low_calls_per_cycle == 10
        assert cfg.eval_probe_max_high_calls_per_cycle == 1

    @pytest.mark.parametrize("value", (-1, 1.5, True))
    def test_eval_probe_max_low_calls_must_be_non_negative_integer(self, value):
        with pytest.raises(ValueError, match="eval_probe_max_low_calls_per_cycle"):
            StrategyArchiveConfig(eval_probe_max_low_calls_per_cycle=value)

    @pytest.mark.parametrize("value", (-1, 1.5, True))
    def test_eval_probe_max_high_calls_must_be_non_negative_integer(self, value):
        with pytest.raises(ValueError, match="eval_probe_max_high_calls_per_cycle"):
            StrategyArchiveConfig(eval_probe_max_high_calls_per_cycle=value)

    def test_prompt_strictness_defaults_to_strict_and_validates(self):
        assert StrategyArchiveConfig().prompt_strictness == "strict"
        for strictness in ("strict", "relaxed"):
            cfg = StrategyArchiveConfig(prompt_strictness=strictness)
            assert cfg.prompt_strictness == strictness
        with pytest.raises(ValueError, match="prompt_strictness"):
            StrategyArchiveConfig(prompt_strictness="bogus")  # type: ignore[arg-type]

    def test_target_nfp_domain_defaults_to_historical_set(self):
        assert StrategyArchiveConfig().target_nfp_domain == (3, 4, 5, 6)

    @pytest.mark.parametrize("value", ((), (3, 0, 5), (3, -4), (3, True), (3, 4.0)))
    def test_target_nfp_domain_rejects_invalid_entries(self, value):
        with pytest.raises(ValueError, match="target_nfp_domain"):
            StrategyArchiveConfig(target_nfp_domain=value)  # type: ignore[arg-type]

    def test_target_nfp_domain_rejects_duplicates(self):
        with pytest.raises(ValueError, match="distinct"):
            StrategyArchiveConfig(target_nfp_domain=(3, 3, 5))

    def test_target_nfp_domain_accepts_non_default(self):
        cfg = StrategyArchiveConfig(target_nfp_domain=(2, 7))
        assert cfg.target_nfp_domain == (2, 7)
