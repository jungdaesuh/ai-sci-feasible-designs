"""OS-native sandbox dispatcher tests (Seatbelt / bwrap).

Exercises the filesystem and network policies rendered by the harness.

Each test is gated to the platform whose primitive it exercises.
"""

from __future__ import annotations

import errno
import socket
import sys
import textwrap
from pathlib import Path

import pytest

from harness.sandbox import (
    SandboxEscapeError,
    SandboxExecutionError,
    _build_sandbox_env,
    _python_runtime_roots,
    _repo_root,
    execute_sandboxed,
)
from harness.sandbox_os import is_darwin, is_linux, run_under_sandbox
from harness.sandbox_policy.bwrap_args import (
    BWRAP_DENY_NETWORK_FLAG,
    BWRAP_MINIMAL_DEV_MOUNT,
    BWRAP_READ_ONLY_ROOT_BIND,
    build_bwrap_argv,
    describe_bwrap_policy,
)
from harness.sandbox_policy.seatbelt_template import render_seatbelt_policy

_WRITE_DENIED = rf"\[Errno ({errno.EPERM}|{errno.EACCES}|{errno.EROFS})\]"

pytestmark = pytest.mark.skipif(
    not (is_darwin() or is_linux()),
    reason="OS-native sandbox runs on macOS or Linux only",
)


def _bwrap_argv(tmp_path: Path) -> list[str]:
    return build_bwrap_argv(
        staging_dir=tmp_path,
        cwd=tmp_path,
        command=["/usr/bin/python3", "-c", "print(1)"],
    )


def _contains_window(argv: list[str], window: tuple[str, ...]) -> bool:
    width = len(window)
    return any(
        tuple(argv[index : index + width]) == window
        for index in range(len(argv) - width + 1)
    )


# ---------------------------------------------------------------------------
# Policy rendering — pure, platform-independent
# ---------------------------------------------------------------------------


class TestSeatbeltTemplate:
    def test_renders_base_plus_writable_staging(self, tmp_path):
        policy = render_seatbelt_policy(
            staging_dir=tmp_path,
            readable_roots=[],
        )
        assert "(deny default)" in policy
        assert f'(allow file-write* (subpath "{tmp_path.resolve()}"))' in policy

    def test_canonicalizes_symlinked_staging(self, tmp_path):
        """Only the resolved staging directory may appear in the write rule."""
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real)
        policy = render_seatbelt_policy(staging_dir=link, readable_roots=[])
        assert str(real.resolve()) in policy
        # The symlink itself does not appear as a writable rule.
        assert f'subpath "{link}"' not in policy

    def test_deduplicates_readable_roots(self, tmp_path):
        root = tmp_path / "x"
        root.mkdir()
        policy = render_seatbelt_policy(
            staging_dir=tmp_path / "stg",
            readable_roots=[root, root],
        )
        assert policy.count(f'(allow file-read* (subpath "{root.resolve()}"))') == 1


class TestBwrapArgs:
    def test_includes_unshare_net_and_writable_staging(self, tmp_path):
        argv = _bwrap_argv(tmp_path)
        assert BWRAP_DENY_NETWORK_FLAG in argv
        # writable bind: staging mapped to its canonical realpath in-place.
        canonical = str(tmp_path.resolve())
        # Find the --bind <staging> <staging> pair.
        for idx, token in enumerate(argv):
            if token == "--bind" and argv[idx + 1] == canonical:
                assert argv[idx + 2] == canonical
                break
        else:
            pytest.fail("missing --bind <staging> <staging> pair")

    def test_keeps_tmp_read_only_from_host_root_bind(self, tmp_path):
        argv = _bwrap_argv(tmp_path)
        assert _contains_window(argv, BWRAP_READ_ONLY_ROOT_BIND)
        assert _contains_window(argv, BWRAP_MINIMAL_DEV_MOUNT)
        assert "--tmpfs" not in argv

    def test_bwrap_policy_summary_matches_tmp_and_network_argv_contract(self):
        summary = describe_bwrap_policy()
        assert "persistent writes to staging only" in summary
        assert "/tmp read-only" in summary
        assert "minimal /dev" in summary
        assert BWRAP_DENY_NETWORK_FLAG in summary
        assert "--tmpfs" not in summary


# ---------------------------------------------------------------------------
# Layer 2 end-to-end smoke tests (run on the active platform only)
# ---------------------------------------------------------------------------


class TestExecuteSandboxedOSLayer:
    def test_sandbox_os_hello_world(self, tmp_path):
        """The OS layer can launch a trivial Python script."""
        source = "x = 1 + 1\n"
        bundles = execute_sandboxed(source, tmp_path / "parents", timeout=20).candidates
        assert bundles == []

    def test_sandbox_os_blocks_tmp_escape(self, tmp_path):
        """The OS must deny writes to a test-owned path outside staging."""
        target = tmp_path / "outside.txt"
        source = textwrap.dedent(f"""\
            from pathlib import Path
            Path({str(target)!r}).write_text("changed")
        """)
        with pytest.raises(SandboxExecutionError, match=_WRITE_DENIED):
            execute_sandboxed(source, tmp_path / "parents", timeout=20)
        assert not target.exists()

    def test_sandbox_os_blocks_symlink_escape(self, tmp_path):
        """A link in staging cannot grant write access to an existing file."""
        target = tmp_path / "outside.txt"
        target.write_text("unchanged")
        source = textwrap.dedent(f"""\
            from pathlib import Path
            link = Path("escape")
            link.symlink_to({str(target)!r})
            try:
                link.write_text("changed")
            except OSError as exc:
                if exc.errno not in ({errno.EPERM}, {errno.EACCES}, {errno.EROFS}):
                    raise
        """)
        # If the link was created, post-execution validation must also reject it.
        with pytest.raises(
            (SandboxExecutionError, SandboxEscapeError),
            match=_WRITE_DENIED + r"|Files written outside staging directory.*escape",
        ):
            execute_sandboxed(source, tmp_path / "parents", timeout=20)
        assert target.read_text() == "unchanged"

    def test_sandbox_os_blocks_network_when_denied(self, tmp_path):
        """A test-owned TCP listener is reachable only outside the sandbox."""
        staging = tmp_path / "staging"
        staging.mkdir()
        with socket.create_server(("127.0.0.1", 0)) as listener:
            address = listener.getsockname()
            with socket.create_connection(address, timeout=3):
                pass

            script = staging / "network_probe.py"
            script.write_text(
                textwrap.dedent(f"""\
                    import errno
                    import socket

                    try:
                        with socket.create_connection({address!r}, timeout=3):
                            raise RuntimeError("connected to host listener")
                    except OSError as exc:
                        if exc.errno not in (
                            errno.EACCES, errno.EPERM, errno.ECONNREFUSED,
                            errno.ENETUNREACH, errno.EHOSTUNREACH,
                        ):
                            raise
                        print("DENIED")
                """)
            )
            result = run_under_sandbox(
                command=[sys.executable, str(script)],
                staging_dir=staging,
                readable_roots=[_repo_root(), *_python_runtime_roots()],
                cwd=staging,
                env=_build_sandbox_env(staging),
                timeout=10,
            )

        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == b"DENIED"


# ---------------------------------------------------------------------------
# Dataset import smoke test
# ---------------------------------------------------------------------------


def test_datasets_imports_cleanly_inside_sandbox(tmp_path):
    """`from datasets import load_dataset` must complete without crashing
    inside the OS sandbox.

    A transitive dependency opens the null device for reading and writing
    at import time. This test imports the library without fetching rows.
    """
    pytest.importorskip(
        "datasets",
        reason="requires datasets in the test environment",
    )
    source = textwrap.dedent("""\
        import json
        from pathlib import Path

        from datasets import load_dataset  # noqa: F401 — proves import works

        # A collected boundary proves the script ran past the import.
        boundary = {
            "r_cos": [[1.0, 0.0, 0.0], [0.0, 0.05, 0.0]],
            "z_sin": [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
            "n_field_periods": 3,
            "is_stellarator_symmetric": True,
        }
        Path("candidate_0.json").write_text(json.dumps(boundary))
    """)
    bundles = execute_sandboxed(source, tmp_path / "parents", timeout=60).candidates
    assert len(bundles) == 1, (
        "datasets import succeeded and candidate_0.json was collected"
    )
