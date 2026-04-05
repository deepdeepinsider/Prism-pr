from __future__ import annotations

import json
import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, patch, MagicMock

from ristretto.api.main import app
from ristretto.core.storage.db import RistrettoDB


@pytest.fixture
async def db(tmp_path):
    dsn = f"sqlite+aiosqlite:///{tmp_path}/e2e_test.db"
    database = RistrettoDB(dsn)
    await database.init()
    return database


@pytest.fixture
def pr_payload():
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


async def test_health():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_webhook_pr_opened_returns_score(pr_payload, db):
    with patch("ristretto.api.routers.webhook._get_db") as mock_get_db, \
         patch("ristretto.api.routers.webhook._get_arq_pool", return_value=None):
        mock_get_db.return_value = db
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/webhook/github",
                content=json.dumps(pr_payload),
                headers={"x-github-event": "pull_request", "content-type": "application/json"},
            )
    assert resp.status_code == 200
    data = resp.json()
    assert "risk_score" in data
    assert "risk_level" in data
    assert data["risk_level"] in ("LOW", "MEDIUM", "HIGH")
    assert 0.0 <= data["risk_score"] <= 1.0
    assert "top_factors" in data
    assert "model_used" in data


async def test_webhook_non_pr_event_ignored():
    payload = {"ref": "refs/heads/main", "commits": []}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/webhook/github",
            content=json.dumps(payload),
            headers={"x-github-event": "push", "content-type": "application/json"},
        )
    assert resp.status_code == 200
    assert resp.json().get("ignored") is True


async def test_webhook_then_scores_readable(pr_payload, db):
    with patch("ristretto.api.routers.webhook._get_db") as mock_get_db, \
         patch("ristretto.api.routers.webhook._get_arq_pool", return_value=None), \
         patch("ristretto.api.routers.scores._get_db") as mock_scores_get_db:
        mock_get_db.return_value = db
        mock_scores_get_db.return_value = db
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            await client.post(
                "/webhook/github",
                content=json.dumps(pr_payload),
                headers={"x-github-event": "pull_request", "content-type": "application/json"},
            )
            resp = await client.get("/scores/org%2Frepo/42?tenant_id=default")

    assert resp.status_code == 200
    data = resp.json()
    assert data["pr_number"] == 42
    assert len(data["scores"]) == 1
    assert 0.0 <= data["scores"][0]["score"] <= 1.0


async def test_reload_nonexistent_tenant():
    with patch("ristretto.api.main._registry") as mock_registry:
        mock_registry.load_from_disk = MagicMock()
        mock_registry.get_model.return_value = None
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/reload/nonexistent_tenant_xyz")
    assert resp.status_code == 404
    assert resp.json()["code"] == 404
