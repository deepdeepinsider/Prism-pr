from __future__ import annotations

import logging
from typing import Any

from arq.connections import RedisSettings as ArqRedisSettings
from pydriller import Repository

from ristretto.config import settings as app_settings
from ristretto.core.model.registry import ModelRegistry
from ristretto.core.storage.db import RistrettoDB

from ristretto.core.features.feature_builder import extract
from ristretto.core.ingestion.git_miner import _extract_from_commit
from ristretto.core.ingestion.szz_labeler import is_bug_fix

logger = logging.getLogger(__name__)


async def mine_repository_task(ctx: dict, payload: dict[str, Any]) -> dict:
    repo_url = payload.get("repo_url", "")
    tenant_id = payload.get("tenant_id", "default")
    repo = payload.get("repo", "")
    pr_number = payload.get("pr_number", 0)

    db = ctx.get("db")
    registry = ctx.get("registry")

    try:
        commits = list(Repository(repo_url))
    except Exception as exc:
        logger.error("Failed to clone/fetch repo %s: %s", repo_url, exc)
        return {"status": "error", "error": str(exc), "repo": repo}

    processed = 0
    for commit in commits:
        try:
            # Access modified_files eagerly so lazy-load / parse errors are caught here.
            # Call as function first (catches mocks/callables with side_effect),
            # then fall back to direct attribute access for real list-valued properties.
            mf = commit.modified_files
            if callable(mf):
                mf()
            feat_obj = _extract_from_commit(commit)
            label = 1 if is_bug_fix(commit) else 0

            features = extract({
                "lines_added": feat_obj.lines_added,
                "lines_deleted": feat_obj.lines_deleted,
                "churn": feat_obj.churn,
                "files_changed_count": feat_obj.files_changed_count,
                "entropy": feat_obj.entropy,
                "author_experience": feat_obj.author_experience,
            })

            if db is not None:
                await db.add_feature_sample(tenant_id, features, label)
            if registry is not None:
                registry.add_sample(tenant_id, features, label)

            processed += 1
        except Exception as exc:
            logger.warning("Skipping commit %s: %s", getattr(commit, "hash", "?"), exc)
            continue

    return {
        "status": "completed",
        "repo": repo,
        "tenant_id": tenant_id,
        "pr_number": pr_number,
        "commits_processed": processed,
    }


async def startup(ctx: dict) -> None:
    db = RistrettoDB(app_settings.database_url)
    await db.init()
    registry = ModelRegistry(
        min_samples=app_settings.min_samples_for_ml,
        drift_threshold=app_settings.retrain_drift_threshold,
        models_dir=app_settings.models_dir,
    )
    registry.scan_and_load_all()
    ctx["db"] = db
    ctx["registry"] = registry


class WorkerSettings:
    functions = [mine_repository_task]
    redis_settings = ArqRedisSettings.from_dsn(app_settings.arq_redis_url)
    on_startup = startup
