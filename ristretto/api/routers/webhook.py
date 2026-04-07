from __future__ import annotations

import json
import hmac
import hashlib

from fastapi import APIRouter, Header, HTTPException, Request, BackgroundTasks

from ristretto.config import settings
from ristretto.core.features.feature_builder import extract
from ristretto.core.scorer.risk_scorer import RiskScorer
from ristretto.core.storage.db import RistrettoDB

router = APIRouter(prefix="/webhook", tags=["webhook"])

_scorer = RiskScorer()
_db: RistrettoDB | None = None
_db_initialized: bool = False
_arq_pool = None


def _get_db() -> RistrettoDB:
    global _db
    if _db is None:
        _db = RistrettoDB(settings.database_url)
    return _db


def _get_arq_pool():
    return _arq_pool


def set_arq_pool(pool) -> None:
    global _arq_pool
    _arq_pool = pool


def _verify_signature(body: bytes, sig_header: str | None) -> bool:
    if not settings.github_webhook_secret:
        return True
    if not sig_header:
        return False
    expected = "sha256=" + hmac.new(
        settings.github_webhook_secret.encode(), body, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, sig_header)


@router.post("/github")
async def github_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_github_event: str | None = Header(None),
    x_hub_signature_256: str | None = Header(None),
):
    global _db_initialized

    body = await request.body()

    if not _verify_signature(body, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="Invalid signature")

    if x_github_event not in ("pull_request",):
        return {"ignored": True, "event": x_github_event}

    payload = json.loads(body)
    action = payload.get("action", "")
    if action not in ("opened", "synchronize"):
        return {"ignored": True, "action": action}

    pr = payload.get("pull_request", {})
    repo = payload.get("repository", {}).get("full_name", "")
    pr_number = pr.get("number", 0)
    tenant_id = "default"

    features = extract({
        "lines_added": pr.get("additions", 0),
        "lines_deleted": pr.get("deletions", 0),
        "files_changed_count": pr.get("changed_files", 0),
    })

    result = _scorer.score(features)

    db = _get_db()
    if not _db_initialized:
        await db.init()
        _db_initialized = True
    await db.upsert_pr_score(
        tenant_id=tenant_id,
        repo=repo,
        pr_number=pr_number,
        score=result.score,
        risk_level=result.level.value,
        top_factors=result.top_factors,
        model_used=result.model_used,
    )

    pool = _get_arq_pool()
    if pool is not None:
        repo_url = payload.get("repository", {}).get("clone_url", "")
        if not repo_url and repo:
            repo_url = f"https://github.com/{repo}.git"
        await pool.enqueue_job(
            "mine_repository_task",
            {
                "repo": repo,
                "repo_url": repo_url,
                "pr_number": pr_number,
                "tenant_id": tenant_id,
            },
        )

    return {
        "risk_score": result.score,
        "risk_level": result.level,
        "top_factors": result.top_factors,
        "model_used": result.model_used,
    }
