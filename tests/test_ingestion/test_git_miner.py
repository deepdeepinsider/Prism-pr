import pytest
from unittest.mock import MagicMock
from ristretto.core.ingestion.git_miner import (
    CommitFeatures,
    _extract_from_commit,
    _entropy,
    _filter_by_sha,
    _author_experience,
)


def make_mod(path: str, added: int = 0, deleted: int = 0):
    m = MagicMock()
    m.new_path = path
    m.old_path = path
    m.added_lines = added
    m.deleted_lines = deleted
    return m


def make_commit(sha="abc", author="alice", mods=None, parents=None):
    c = MagicMock()
    c.hash = sha
    c.author = MagicMock()
    c.author.name = author
    c.modified_files = mods or []
    c.parents = parents or ["parent1"]
    return c


def test_extract_churn():
    mods = [make_mod("src/a.py", 50, 20), make_mod("src/b.py", 30, 10)]
    commit = make_commit(mods=mods)
    feat = _extract_from_commit(commit)
    assert feat.lines_added == 80
    assert feat.lines_deleted == 30
    assert feat.churn == 110


def test_extract_files_changed():
    mods = [make_mod("src/a.py"), make_mod("src/b.py"), make_mod("src/c.py")]
    commit = make_commit(mods=mods)
    feat = _extract_from_commit(commit)
    assert feat.files_changed_count == 3


def test_entropy_concentrated():
    files = ["src/a.py"] * 10
    e = _entropy(files)
    assert e == pytest.approx(0.0)


def test_entropy_spread():
    files = ["src/a.py", "src/b.py", "src/c.py", "src/d.py"]
    e = _entropy(files)
    assert e > 1.0


def test_entropy_empty():
    assert _entropy([]) == pytest.approx(0.0)


def test_merge_commit_detection():
    commit = make_commit(parents=["p1", "p2"])
    feat = _extract_from_commit(commit)
    assert feat.is_merge is True


def test_non_merge_commit():
    commit = make_commit(parents=["p1"])
    feat = _extract_from_commit(commit)
    assert feat.is_merge is False


def test_author_experience():
    history = {
        "sha_old1": {"author": "alice", "files": ["src/a.py", "src/b.py"]},
        "sha_old2": {"author": "alice", "files": ["src/a.py"]},
        "sha_old3": {"author": "bob", "files": ["src/a.py"]},
    }
    exp = _author_experience("alice", ["src/a.py"], history)
    assert exp == 2


def test_author_experience_zero_for_new_author():
    history = {}
    exp = _author_experience("newbie", ["src/main.py"], history)
    assert exp == 0


def test_filter_by_sha():
    c1 = MagicMock()
    c1.hash = "sha1"
    c2 = MagicMock()
    c2.hash = "sha2"
    c3 = MagicMock()
    c3.hash = "sha3"
    result = _filter_by_sha([c1, c2, c3], {"sha1", "sha3"})
    assert len(result) == 2
    assert c2 not in result


def test_extract_sha_and_author():
    mods = [make_mod("src/x.py", 10, 5)]
    commit = make_commit(sha="deadbeef", author="charlie", mods=mods)
    feat = _extract_from_commit(commit)
    assert feat.sha == "deadbeef"
    assert feat.author == "charlie"
