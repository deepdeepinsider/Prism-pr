from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CommitFeatures:
    sha: str
    author: str
    lines_added: int
    lines_deleted: int
    churn: int
    files_changed_count: int
    entropy: float
    author_experience: int
    is_merge: bool


def _entropy(files: list[str]) -> float:
    if not files:
        return 0.0
    counts: dict[str, int] = {}
    for f in files:
        counts[f] = counts.get(f, 0) + 1
    total = len(files)
    result = 0.0
    for c in counts.values():
        p = c / total
        if p > 0:
            result -= p * math.log2(p)
    return result


def _author_experience(author: str, files: list[str], history: dict) -> int:
    count = 0
    for sha, info in history.items():
        if info.get("author") == author:
            for f in files:
                if f in info.get("files", []):
                    count += 1
    return count


def _extract_from_commit(commit: Any, history: dict | None = None) -> CommitFeatures:
    if history is None:
        history = {}

    added = getattr(commit, "lines", None)
    if added is None:
        insertions = getattr(commit, "insertions", 0) or 0
        deletions = getattr(commit, "deletions", 0) or 0
    else:
        insertions = commit.lines.get("insertions", 0) if isinstance(commit.lines, dict) else getattr(commit, "insertions", 0) or 0
        deletions = commit.lines.get("deletions", 0) if isinstance(commit.lines, dict) else getattr(commit, "deletions", 0) or 0

    # Try pydriller commit attributes
    _mods_attr = getattr(commit, "modifications", None)
    if isinstance(_mods_attr, list) and _mods_attr:
        mods = commit.modifications
        insertions = sum(getattr(m, "added_lines", 0) or 0 for m in mods)
        deletions = sum(getattr(m, "deleted_lines", 0) or 0 for m in mods)
        file_paths = [getattr(m, "new_path", "") or getattr(m, "old_path", "") or "" for m in mods]
    elif hasattr(commit, "modified_files"):
        mods = commit.modified_files
        insertions = sum(getattr(m, "added_lines", 0) or 0 for m in mods)
        deletions = sum(getattr(m, "deleted_lines", 0) or 0 for m in mods)
        file_paths = [getattr(m, "new_path", "") or getattr(m, "old_path", "") or "" for m in mods]
    else:
        file_paths = list(getattr(commit, "files", []) or [])

    sha = getattr(commit, "hash", "") or getattr(commit, "sha", "") or ""
    author = getattr(commit, "author", None)
    if author is None:
        author_name = ""
    elif isinstance(author, str):
        author_name = author
    else:
        author_name = getattr(author, "name", "") or ""

    is_merge = len(getattr(commit, "parents", []) or []) > 1

    exp = _author_experience(author_name, file_paths, history)

    return CommitFeatures(
        sha=sha,
        author=author_name,
        lines_added=insertions,
        lines_deleted=deletions,
        churn=insertions + deletions,
        files_changed_count=len(file_paths),
        entropy=_entropy(file_paths),
        author_experience=exp,
        is_merge=is_merge,
    )


def _filter_by_sha(commits: list[Any], shas: set[str]) -> list[Any]:
    return [c for c in commits if (getattr(c, "hash", None) or getattr(c, "sha", None) or "") in shas]
