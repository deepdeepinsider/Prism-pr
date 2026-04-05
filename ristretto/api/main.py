from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from ristretto.api.routers import webhook, scores
from ristretto.config import settings
from ristretto.core.model.registry import ModelRegistry
from ristretto.core.storage.db import RistrettoDB

_db = RistrettoDB(settings.database_url)
_registry = ModelRegistry(
    min_samples=settings.min_samples_for_ml,
    drift_threshold=settings.retrain_drift_threshold,
    models_dir=settings.models_dir,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await _db.init()
    _registry.scan_and_load_all()
    try:
        from arq import create_pool
        from arq.connections import RedisSettings
        pool = await create_pool(RedisSettings.from_dsn(settings.arq_redis_url))
        webhook.set_arq_pool(pool)
    except Exception:
        pass
    yield


app = FastAPI(title="Ristretto", version="0.1.0", lifespan=lifespan)

app.include_router(webhook.router)
app.include_router(scores.router)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/reload/{tenant_id}")
async def reload_model(tenant_id: str):
    _registry.load_from_disk(tenant_id)
    model = _registry.get_model(tenant_id)
    if model is None:
        return JSONResponse(
            status_code=404,
            content={"error": "no model found", "code": 404},
        )
    return {"tenant_id": tenant_id, "loaded": True}
