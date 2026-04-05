from unittest.mock import patch, MagicMock
from httpx import AsyncClient, ASGITransport
from ristretto.api.main import app


async def test_reload_returns_404_when_no_model():
    with patch("ristretto.api.main._registry") as mock_registry:
        mock_registry.load_from_disk = MagicMock()
        mock_registry.get_model.return_value = None

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/reload/no_such_tenant")

    assert resp.status_code == 404
    assert resp.json()["code"] == 404


async def test_reload_returns_200_when_model_loaded():
    with patch("ristretto.api.main._registry") as mock_registry:
        mock_registry.load_from_disk = MagicMock()
        mock_registry.get_model.return_value = MagicMock()

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/reload/tenant_abc")

    assert resp.status_code == 200
    data = resp.json()
    assert data["tenant_id"] == "tenant_abc"
    assert data["loaded"] is True
