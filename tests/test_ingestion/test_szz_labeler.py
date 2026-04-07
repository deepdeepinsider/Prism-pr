import pytest
from unittest.mock import MagicMock
from ristretto.core.ingestion.szz_labeler import (
    is_bug_fix,
    extract_issue_refs,
    find_inducing_commits,
    label_dataset,
)


def make_commit(msg: str, sha: str = "abc123"):
    c = MagicMock()
    c.msg = msg
    c.hash = sha
    return c


def test_is_bug_fix_detects_fix():
    assert is_bug_fix(make_commit("fix: null pointer exception")) is True


def test_is_bug_fix_detects_bug():
    assert is_bug_fix(make_commit("bug: handle edge case")) is True


def test_is_bug_fix_detects_hotfix():
    assert is_bug_fix(make_commit("hotfix for login flow")) is True


def test_is_bug_fix_ignores_feature():
    assert is_bug_fix(make_commit("add new dashboard component")) is False


def test_is_bug_fix_case_insensitive():
    assert is_bug_fix(make_commit("Fixed the broken test")) is True


def test_extract_issue_refs_single():
    refs = extract_issue_refs(make_commit("fix crash, closes #123"))
    assert refs == [123]


def test_extract_issue_refs_multiple():
    refs = extract_issue_refs(make_commit("fix #42 and #99"))
    assert set(refs) == {42, 99}


def test_extract_issue_refs_none():
    refs = extract_issue_refs(make_commit("refactor internals"))
    assert refs == []


def test_find_inducing_commits_basic():
    blame = {"src/main.py": ["sha1", "sha2"], "src/util.py": ["sha3"]}
    result = find_inducing_commits(blame, filter_trivial=False)
    assert set(result) == {"sha1", "sha2", "sha3"}


def test_find_inducing_commits_filters_trivial():
    blame = {
        "README.md": ["sha_doc"],
        "src/main.py": ["sha_code"],
    }
    result = find_inducing_commits(blame, filter_trivial=True)
    assert "sha_doc" not in result
    assert "sha_code" in result


def test_find_inducing_commits_deduplicates():
    blame = {"src/a.py": ["sha1", "sha1", "sha2"]}
    result = find_inducing_commits(blame, filter_trivial=False)
    assert result.count("sha1") == 1


def test_label_dataset():
    commits = [
        make_commit("fix bug", "sha_bad"),
        make_commit("add feature", "sha_good"),
        make_commit("refactor", "sha_neutral"),
    ]
    blame_map = {"src/main.py": ["sha_bad"]}
    labels = label_dataset(commits, blame_map)
    assert labels["sha_bad"] is True
    assert labels["sha_good"] is False
    assert labels["sha_neutral"] is False


def test_label_dataset_empty():
    labels = label_dataset([], {})
    assert labels == {}
