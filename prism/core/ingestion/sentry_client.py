from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import httpx

_cache: dict[str, tuple[float, "ServiceErrorSignal"]] = {}
CACHE_TTL = 300  # 5 minutes


@dataclass
class ServiceErrorSignal:
    project: str
    crash_rate: float
    error_count: int
    available: bool


async def get_service_error_signal(
    project: str,
    since_hours: int = 720,
    auth_token: str = "",
    org: str = "",
    *,
    _client: httpx.AsyncClient | None = None,
) -> ServiceErrorSignal:
    cache_key = f"{org}:{project}:{since_hours}"
    now = time.monotonic()
    if cache_key in _cache:
        ts, cached = _cache[cache_key]
        if now - ts < CACHE_TTL:
            return cached

    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    url = f"https://sentry.io/api/0/projects/{org}/{project}/stats/"
    params = {"stat": "received", "since": since_hours * 3600}

    close_client = False
    if _client is None:
        _client = httpx.AsyncClient()
        close_client = True

    try:
        for attempt in range(3):
            resp = await _client.get(url, headers=headers, params=params)
            if resp.status_code == 404:
                signal = ServiceErrorSignal(
                    project=project, crash_rate=0.0, error_count=0, available=False
                )
                _cache[cache_key] = (now, signal)
                return signal
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", "1"))
                await asyncio.sleep(retry_after)
                continue
            resp.raise_for_status()
            data = resp.json()
            total = sum(point[1] for point in data) if data else 0
            rate = total / (since_hours * 3600) if since_hours > 0 else 0.0
            signal = ServiceErrorSignal(
                project=project,
                crash_rate=rate,
                error_count=total,
                available=True,
            )
            _cache[cache_key] = (now, signal)
            return signal

        signal = ServiceErrorSignal(
            project=project, crash_rate=0.0, error_count=0, available=False
        )
        return signal
    finally:
        if close_client:
            await _client.aclose()
