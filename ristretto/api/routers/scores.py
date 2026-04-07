from __future__ import annotations

from fastapi import APIRouter

from ristretto.core.storage.db import RistrettoDB
from ristretto.config import settings

router = APIRouter(prefix="/scores", tags=["scores"])

_db: RistrettoDB | None = None


def _get_db() -> RistrettoDB:
    global _db
    if _db is None:
        _db = RistrettoDB(settings.database_url)
    return _db


@router.get("/{repo:path}/{pr_number}")
async def get_scores(repo: str, pr_number: int, tenant_id: str = "default"):
    db = _get_db()
    await db.init()
    scores = await db.get_pr_scores(tenant_id, repo)
    pr_scores = [s for s in scores if s["pr_number"] == pr_number]
    return {"repo": repo, "pr_number": pr_number, "scores": pr_scores}
