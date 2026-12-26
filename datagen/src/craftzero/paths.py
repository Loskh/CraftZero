from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Resolve the current repository/worktree root directory."""
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (
            (candidate / "inference" / "Cargo.toml").is_file()
            and (candidate / "datagen").is_dir()
            and (candidate / "training").is_dir()
        ):
            return candidate
    for candidate in (cur, *cur.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "craftzero").is_dir():
            return candidate
    return cur


def find_main_worktree_root(cwd: Path | None = None) -> Path | None:
    """Resolve the main repository root when running inside a git worktree.

    Checks `CRAFTZERO_MAIN_ROOT` env var first, then inspects a `.git` file
    pointing to `<main>/.git/worktrees/<name>`. Returns None if already in
    the main checkout or if resolution fails.
    """
    env_root = os.environ.get("CRAFTZERO_MAIN_ROOT", "").strip()
    if env_root:
        p = Path(env_root).expanduser().resolve()
        if p.exists():
            return p

    root = find_repo_root(cwd)
    git_entry = root / ".git"
    if not git_entry.is_file():
        return None
    try:
        content = git_entry.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not content.startswith("gitdir:"):
        return None
    gitdir_raw = content.split(":", 1)[1].strip()
    gitdir = Path(gitdir_raw)
    if not gitdir.is_absolute():
        gitdir = (root / gitdir).resolve()
    else:
        gitdir = gitdir.resolve()
    # Expected layout: <main_root>/.git/worktrees/<worktree_name>
    if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
        main_root = gitdir.parent.parent.parent.resolve()
        if main_root != root and main_root.exists():
            return main_root
    return None


def resolve_existing_path(
    rel_path: str | Path,
    explicit: str | Path | None = None,
    extra_roots: Sequence[Path] = (),
) -> Path:
    """Resolve a path checking explicit override -> local root -> extra_roots -> main worktree."""
    if explicit is not None and str(explicit).strip():
        exp = Path(explicit).expanduser()
        if exp.is_absolute() or exp.exists():
            return exp
        rel_path = exp

    p = Path(rel_path)
    if p.is_absolute() and p.exists():
        return p

    local_root = find_repo_root()
    candidates: list[Path] = [local_root / p]
    for r in extra_roots:
        candidates.append(Path(r) / p)
    main_root = find_main_worktree_root(local_root)
    if main_root is not None:
        candidates.append(main_root / p)

    for c in candidates:
        if c.exists():
            return c
    return local_root / p


def default_runs_dirs(explicit: Sequence[str | Path] | None = None) -> list[Path]:
    """Return deduplicated list of runs directories (local + optional read-only main worktree)."""
    result: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen and rp.exists():
            seen.add(rp)
            result.append(rp)

    if explicit:
        for item in explicit:
            _add(Path(item).expanduser())
        if result:
            return result

    local_root = find_repo_root()
    _add(local_root / "runs")
    main_root = find_main_worktree_root(local_root)
    if main_root is not None:
        _add(main_root / "runs")
    return result


def default_data_dirs(explicit: Sequence[str | Path] | None = None) -> list[Path]:
    """Return deduplicated list of data directories (local + optional read-only main worktree)."""
    result: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen and rp.exists():
            seen.add(rp)
            result.append(rp)

    if explicit:
        for item in explicit:
            _add(Path(item).expanduser())
        if result:
            return result

    local_root = find_repo_root()
    _add(local_root / "data")
    main_root = find_main_worktree_root(local_root)
    if main_root is not None:
        _add(main_root / "data")
    return result
