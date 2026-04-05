import pytest
from ristretto.core.storage.db import RistrettoDB


@pytest.fixture
async def db(tmp_path):
    dsn = f"sqlite+aiosqlite:///{tmp_path}/test.db"
    database = RistrettoDB(dsn)
    await database.init()
    return database


async def test_create_and_get_tenant(db):
    await db.create_tenant("tenant_a")
    result = await db.get_tenant("tenant_a")
    assert result is not None
    assert result["tenant_id"] == "tenant_a"


async def test_get_nonexistent_tenant(db):
    result = await db.get_tenant("ghost")
    assert result is None


async def test_create_tenant_idempotent(db):
    await db.create_tenant("t1")
    await db.create_tenant("t1")  # Should not raise
    result = await db.get_tenant("t1")
    assert result is not None


async def test_upsert_pr_score(db):
    await db.create_tenant("t1")
    await db.upsert_pr_score(
        tenant_id="t1",
        repo="org/repo",
        pr_number=42,
        score=0.75,
        risk_level="HIGH",
        top_factors=[["churn", 0.3]],
        model_used="heuristic",
    )
    scores = await db.get_pr_scores("t1", "org/repo")
    assert len(scores) == 1
    assert scores[0]["pr_number"] == 42
    assert scores[0]["score"] == pytest.approx(0.75)


async def test_upsert_updates_existing(db):
    await db.create_tenant("t1")
    await db.upsert_pr_score("t1", "org/repo", 1, 0.5, "MEDIUM", [], "heuristic")
    await db.upsert_pr_score("t1", "org/repo", 1, 0.9, "HIGH", [], "xgboost")
    scores = await db.get_pr_scores("t1", "org/repo")
    assert len(scores) == 1
    assert scores[0]["score"] == pytest.approx(0.9)
    assert scores[0]["model_used"] == "xgboost"


async def test_tenant_isolation(db):
    await db.create_tenant("ta")
    await db.create_tenant("tb")
    await db.upsert_pr_score("ta", "repo", 1, 0.3, "LOW", [], "heuristic")
    await db.upsert_pr_score("tb", "repo", 1, 0.8, "HIGH", [], "heuristic")

    scores_a = await db.get_pr_scores("ta", "repo")
    scores_b = await db.get_pr_scores("tb", "repo")
    assert scores_a[0]["score"] == pytest.approx(0.3)
    assert scores_b[0]["score"] == pytest.approx(0.8)


async def test_feature_sample_accumulation(db):
    await db.create_tenant("t1")
    for i in range(5):
        await db.add_feature_sample("t1", {"churn": float(i)}, i % 2)
    count = await db.get_sample_count("t1")
    assert count == 5


async def test_sample_count_zero_for_new_tenant(db):
    count = await db.get_sample_count("empty_tenant")
    assert count == 0


def test_settings_has_models_dir():
    from ristretto.config import settings
    assert hasattr(settings, "models_dir")
    assert isinstance(settings.models_dir, str)


def test_settings_has_arq_redis_url():
    from ristretto.config import settings
    assert hasattr(settings, "arq_redis_url")
    assert isinstance(settings.arq_redis_url, str)
