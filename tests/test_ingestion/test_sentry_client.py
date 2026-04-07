import pytest
import httpx
from unittest.mock import AsyncMock, MagicMock, patch
from ristretto.core.ingestion import sentry_client
from ristretto.core.ingestion.sentry_client import get_service_error_signal


@pytest.fixture(autouse=True)
def clear_cache():
    sentry_client._cache.clear()
    yield
    sentry_client._cache.clear()


def make_response(status_code: int, json_data=None, headers=None):
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.json.return_value = json_data or []
    resp.headers = headers or {}
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "error", request=MagicMock(), response=resp
        )
    return resp


async def test_fetch_crash_rate(mocker):
    data = [[0, 100], [3600, 200]]
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = make_response(200, data)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    signal = await get_service_error_signal(
        "myproject", since_hours=1, _client=mock_client
    )
    assert signal.available is True
    assert signal.error_count == 300
    assert signal.crash_rate == pytest.approx(300 / 3600)


async def test_return_zero_on_404(mocker):
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = make_response(404)

    signal = await get_service_error_signal(
        "missing_project", _client=mock_client
    )
    assert signal.available is False
    assert signal.crash_rate == 0.0
    assert signal.error_count == 0


async def test_retry_on_429(mocker):
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    resp_429 = make_response(429, headers={"Retry-After": "0"})
    resp_200 = make_response(200, [[0, 50]])
    mock_client.get.side_effect = [resp_429, resp_200]

    mocker.patch("ristretto.core.ingestion.sentry_client.asyncio.sleep", new=AsyncMock())

    signal = await get_service_error_signal(
        "retryproject", _client=mock_client
    )
    assert signal.available is True
    assert mock_client.get.call_count == 2


async def test_cache_same_project(mocker):
    data = [[0, 10]]
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.return_value = make_response(200, data)

    signal1 = await get_service_error_signal("proj", _client=mock_client)
    signal2 = await get_service_error_signal("proj", _client=mock_client)

    assert mock_client.get.call_count == 1
    assert signal1.error_count == signal2.error_count


async def test_zero_signal_available_false():
    signal = sentry_client.ServiceErrorSignal(
        project="x", crash_rate=0.0, error_count=0, available=False
    )
    assert signal.available is False
    assert signal.crash_rate == 0.0
