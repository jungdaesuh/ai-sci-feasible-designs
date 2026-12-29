"""Render the per-call Seatbelt policy.

The base policy (``seatbelt_base.sbpl``) is closed-by-default with reads
allowed for system libraries and /dev/null writes. The dispatcher
appends:

  * ``(allow file-read* (subpath "<root>"))`` for each ``readable_roots``
    entry — the repo, the venv, the parents-copy dir, etc.
  * ``(allow file-write* (subpath "<staging>"))`` for the per-call staging
    dir.

Both lists are canonicalized via :func:`pathlib.Path.resolve` before
substitution so symlinks inside the writable / readable region cannot
extend the rule beyond the resolved root (Codex CLI's
``normalize_path_for_sandbox`` pattern).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

_BASE_POLICY_PATH = Path(__file__).with_name("seatbelt_base.sbpl")


def _canonical(path: Path) -> str:
    return str(Path(path).resolve(strict=False))


def _escape_seatbelt_string(value: str) -> str:
    """Escape a path for inclusion inside a Seatbelt ``"..."`` literal.

    Seatbelt strings are Scheme-style; double quotes and backslashes are
    the only metacharacters we have to defend against in a filesystem
    path. The actual paths we substitute are always absolute and
    Path.resolve'd, so the surface is narrow.
    """
    return value.replace("\\", "\\\\").replace('"', '\\"')


def render_seatbelt_policy(
    *,
    staging_dir: Path,
    readable_roots: Iterable[Path],
) -> str:
    """Return a complete ``.sbpl`` policy as a string.

    ``staging_dir`` is the *only* writable region appended to the base
    policy. Each entry in ``readable_roots`` becomes one
    ``(allow file-read* (subpath "..."))`` rule.
    """
    base = _BASE_POLICY_PATH.read_text(encoding="utf-8")
    staging_canonical = _escape_seatbelt_string(_canonical(staging_dir))
    extra_lines: list[str] = [
        "",
        "; ----- per-call writable region (staging dir, canonicalized) -----",
        f'(allow file-write* (subpath "{staging_canonical}"))',
        f'(allow file-read* (subpath "{staging_canonical}"))',
        "",
        "; ----- per-call readable roots (canonicalized) -----",
    ]
    seen: set[str] = set()
    for root in readable_roots:
        canonical = _canonical(root)
        if canonical in seen:
            continue
        seen.add(canonical)
        escaped = _escape_seatbelt_string(canonical)
        extra_lines.append(f'(allow file-read* (subpath "{escaped}"))')
    return base + "\n".join(extra_lines) + "\n"
