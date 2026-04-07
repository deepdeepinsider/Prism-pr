import re
from typing import Any

BUG_PATTERNS = re.compile(
    r"\b(fix\w*|bug|defect|error|issue|patch|hotfix|resolv\w*|repair|revert)\b",
    re.IGNORECASE,
)
ISSUE_REF_PATTERN = re.compile(r"#(\d+)")
TRIVIAL_EXTENSIONS = {".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml"}


def is_bug_fix(commit: Any) -> bool:
    msg = getattr(commit, "msg", "") or ""
    return bool(BUG_PATTERNS.search(msg))


def extract_issue_refs(commit: Any) -> list[int]:
    msg = getattr(commit, "msg", "") or ""
    return [int(n) for n in ISSUE_REF_PATTERN.findall(msg)]


def _is_trivial(filepath: str) -> bool:
    for ext in TRIVIAL_EXTENSIONS:
        if filepath.lower().endswith(ext):
            return True
    return False


def find_inducing_commits(
    blame_result: dict[str, list[str]], filter_trivial: bool = True
) -> list[str]:
    inducing: list[str] = []
    for filepath, shas in blame_result.items():
        if filter_trivial and _is_trivial(filepath):
            continue
        inducing.extend(shas)
    return list(set(inducing))


def label_dataset(
    commits: list[Any], blame_map: dict[str, list[str]]
) -> dict[str, bool]:
    inducing_shas = set(find_inducing_commits(blame_map, filter_trivial=True))
    result: dict[str, bool] = {}
    for commit in commits:
        sha = getattr(commit, "hash", None) or getattr(commit, "sha", None) or ""
        result[sha] = sha in inducing_shas
    return result
