from unittest.mock import AsyncMock, MagicMock, patch
from ristretto.workers.mining_worker import mine_repository_task


def make_mock_commit(sha, author, added, deleted, files, is_bug=False):
    mod = MagicMock()
    mod.new_path = files[0] if files else "src/a.py"
    mod.old_path = files[0] if files else "src/a.py"
    mod.added_lines = added
    mod.deleted_lines = deleted

    commit = MagicMock()
    commit.hash = sha
    commit.author = MagicMock()
    commit.author.name = author
    commit.modified_files = [mod]
    commit.parents = ["parent"]
    commit.msg = "fix: bug" if is_bug else "add feature"
    return commit


async def test_mining_worker_calls_db_add_feature_sample():
    commits = [
        make_mock_commit("sha1", "alice", 100, 20, ["src/a.py"], is_bug=False),
        make_mock_commit("sha2", "bob", 50, 10, ["src/b.py"], is_bug=True),
    ]
    mock_db = AsyncMock()
    mock_registry = MagicMock()
    ctx = {"db": mock_db, "registry": mock_registry}
    payload = {"repo": "org/repo", "pr_number": 1, "tenant_id": "t1", "repo_url": "https://github.com/org/repo"}

    with patch("ristretto.workers.mining_worker.Repository") as MockRepo:
        MockRepo.return_value.__iter__ = MagicMock(return_value=iter(commits))
        result = await mine_repository_task(ctx, payload)

    assert result["status"] == "completed"
    assert mock_db.add_feature_sample.await_count == 2


async def test_mining_worker_adds_samples_to_registry():
    commits = [make_mock_commit("sha1", "alice", 10, 5, ["src/x.py"])]
    mock_db = AsyncMock()
    mock_registry = MagicMock()
    ctx = {"db": mock_db, "registry": mock_registry}
    payload = {"repo": "org/repo", "pr_number": 2, "tenant_id": "t2", "repo_url": "https://github.com/org/repo"}

    with patch("ristretto.workers.mining_worker.Repository") as MockRepo:
        MockRepo.return_value.__iter__ = MagicMock(return_value=iter(commits))
        await mine_repository_task(ctx, payload)

    mock_registry.add_sample.assert_called_once()
    call_args = mock_registry.add_sample.call_args
    assert call_args[0][0] == "t2"
    assert isinstance(call_args[0][1], dict)
    assert call_args[0][2] in (0, 1)


async def test_mining_worker_handles_clone_error():
    mock_db = AsyncMock()
    mock_registry = MagicMock()
    ctx = {"db": mock_db, "registry": mock_registry}
    payload = {"repo": "org/repo", "pr_number": 3, "tenant_id": "t3", "repo_url": "https://github.com/org/repo"}

    with patch("ristretto.workers.mining_worker.Repository", side_effect=Exception("clone failed")):
        result = await mine_repository_task(ctx, payload)

    assert result["status"] == "error"
    assert "clone failed" in result["error"]


async def test_mining_worker_skips_bad_commit():
    good = make_mock_commit("sha_good", "alice", 10, 5, ["src/a.py"])
    bad = MagicMock()
    bad.hash = "sha_bad"
    bad.author = MagicMock()
    bad.author.name = "bob"
    bad.modified_files = MagicMock(side_effect=Exception("parse error"))
    bad.parents = ["p"]
    bad.msg = "add feature"

    mock_db = AsyncMock()
    mock_registry = MagicMock()
    ctx = {"db": mock_db, "registry": mock_registry}
    payload = {"repo": "org/repo", "pr_number": 4, "tenant_id": "t4", "repo_url": "https://github.com/org/repo"}

    with patch("ristretto.workers.mining_worker.Repository") as MockRepo:
        MockRepo.return_value.__iter__ = MagicMock(return_value=iter([bad, good]))
        result = await mine_repository_task(ctx, payload)

    assert result["status"] == "completed"
    assert mock_db.add_feature_sample.await_count == 1


def test_worker_settings_has_redis_settings():
    from ristretto.workers.mining_worker import WorkerSettings
    assert WorkerSettings.redis_settings is not None


def test_worker_settings_on_startup_defined():
    from ristretto.workers.mining_worker import WorkerSettings
    assert hasattr(WorkerSettings, "on_startup")
