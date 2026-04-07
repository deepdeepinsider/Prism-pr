import json
import pytest
from httpx import AsyncClient, ASGITransport
from ristretto.api.main import app


@pytest.fixture
def pr_opened_payload():
    return {
        "action": "opened",
        "pull_request": {
            "number": 42,
            "additions": 500,
            "deletions": 100,
            "changed_files": 15,
        },
        "repository": {"full_name": "org/repo"},
    }


@pytest.fixture
def pr_synchronize_payload():
    return {
        "action": "synchronize",
        "pull_request": {
            "number": 43,
            "additions": 50,
            "deletions": 10,
            "changed_files": 3,
        },
        "repository": {"full_name": "org/repo"},
    }


async def test_pr_opened_returns_score(pr_opened_payload):
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/webhook/github",
            content=json.dumps(pr_opened_payload),
            headers={"x-github-event": "pull_request", "content-type": "application/json"},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert "risk_score" in data
    assert "risk_level" in data
    assert 0.0 <= data["risk_score"] <= 1.0


async def test_pr_synchronize_returns_score(pr_synchronize_payload):
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/webhook/github",
            content=json.dumps(pr_synchronize_payload),
            headers={"x-github-event": "pull_request", "content-type": "application/json"},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert "risk_score" in data


async def test_non_pr_event_ignored(push_payload):
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/webhook/github",
            content=json.dumps(push_payload),
            headers={"x-github-event": "push", "content-type": "application/json"},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("ignored") is True


async def test_pr_closed_ignored():
    payload = {"action": "closed", "pull_request": {}}
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/webhook/github",
            content=json.dumps(payload),
            headers={"x-github-event": "pull_request", "content-type": "application/json"},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("ignored") is True


async def test_health_endpoint():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


from unittest.mock import AsyncMock, patch, MagicMock


async def test_pr_score_persisted_to_db(pr_opened_payload):
    with patch("ristretto.api.routers.webhook._get_db") as mock_get_db, \
         patch("ristretto.api.routers.webhook._get_arq_pool", return_value=None):
        mock_db = AsyncMock()
        mock_get_db.return_value = mock_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/webhook/github",
                content=json.dumps(pr_opened_payload),
                headers={"x-github-event": "pull_request", "content-type": "application/json"},
            )

        assert resp.status_code == 200
        mock_db.upsert_pr_score.assert_awaited_once()
        call_kwargs = mock_db.upsert_pr_score.call_args.kwargs
        assert call_kwargs["pr_number"] == 42
        assert call_kwargs["repo"] == "org/repo"
        assert 0.0 <= call_kwargs["score"] <= 1.0


async def test_mining_job_enqueued_on_pr(pr_opened_payload):
    with patch("ristretto.api.routers.webhook._get_db") as mock_get_db, \
         patch("ristretto.api.routers.webhook._get_arq_pool") as mock_get_pool:
        mock_get_db.return_value = AsyncMock()
        mock_pool = AsyncMock()
        mock_get_pool.return_value = mock_pool

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/webhook/github",
                content=json.dumps(pr_opened_payload),
                headers={"x-github-event": "pull_request", "content-type": "application/json"},
            )

        assert resp.status_code == 200
        mock_pool.enqueue_job.assert_awaited_once_with(
            "mine_repository_task",
            {
                "repo": "org/repo",
                "repo_url": "https://github.com/org/repo.git",
                "pr_number": 42,
                "tenant_id": "default",
            },
        )
