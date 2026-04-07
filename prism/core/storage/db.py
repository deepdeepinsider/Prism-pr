from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


class TenantRow(Base):
    __tablename__ = "tenants"
    id = Column(Integer, primary_key=True)
    tenant_id = Column(String, unique=True, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class PRScoreRow(Base):
    __tablename__ = "pr_scores"
    id = Column(Integer, primary_key=True)
    tenant_id = Column(String, nullable=False, index=True)
    repo = Column(String, nullable=False)
    pr_number = Column(Integer, nullable=False)
    score = Column(Float, nullable=False)
    risk_level = Column(String, nullable=False)
    top_factors = Column(JSON, nullable=True)
    model_used = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    __table_args__ = (UniqueConstraint("tenant_id", "repo", "pr_number", name="uq_tenant_repo_pr"),)


class FeatureSampleRow(Base):
    __tablename__ = "feature_samples"
    id = Column(Integer, primary_key=True)
    tenant_id = Column(String, nullable=False, index=True)
    features = Column(JSON, nullable=False)
    label = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class RistrettoDB:
    def __init__(self, dsn: str):
        self._engine = create_async_engine(dsn, echo=False)
        self._session_factory = sessionmaker(
            self._engine, class_=AsyncSession, expire_on_commit=False
        )

    async def init(self) -> None:
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def create_tenant(self, tenant_id: str) -> None:
        async with self._session_factory() as session:
            existing = await session.execute(
                select(TenantRow).where(TenantRow.tenant_id == tenant_id)
            )
            if existing.scalar_one_or_none() is None:
                session.add(TenantRow(tenant_id=tenant_id))
                await session.commit()

    async def get_tenant(self, tenant_id: str) -> dict | None:
        async with self._session_factory() as session:
            result = await session.execute(
                select(TenantRow).where(TenantRow.tenant_id == tenant_id)
            )
            row = result.scalar_one_or_none()
            if row is None:
                return None
            return {"tenant_id": row.tenant_id, "created_at": row.created_at}

    async def upsert_pr_score(
        self,
        tenant_id: str,
        repo: str,
        pr_number: int,
        score: float,
        risk_level: str,
        top_factors: list,
        model_used: str,
    ) -> None:
        async with self._session_factory() as session:
            result = await session.execute(
                select(PRScoreRow).where(
                    PRScoreRow.tenant_id == tenant_id,
                    PRScoreRow.repo == repo,
                    PRScoreRow.pr_number == pr_number,
                )
            )
            row = result.scalar_one_or_none()
            if row is None:
                session.add(
                    PRScoreRow(
                        tenant_id=tenant_id,
                        repo=repo,
                        pr_number=pr_number,
                        score=score,
                        risk_level=risk_level,
                        top_factors=top_factors,
                        model_used=model_used,
                    )
                )
            else:
                row.score = score
                row.risk_level = risk_level
                row.top_factors = top_factors
                row.model_used = model_used
            await session.commit()

    async def get_pr_scores(self, tenant_id: str, repo: str) -> list[dict]:
        async with self._session_factory() as session:
            result = await session.execute(
                select(PRScoreRow).where(
                    PRScoreRow.tenant_id == tenant_id,
                    PRScoreRow.repo == repo,
                )
            )
            rows = result.scalars().all()
            return [
                {
                    "pr_number": r.pr_number,
                    "score": r.score,
                    "risk_level": r.risk_level,
                    "top_factors": r.top_factors,
                    "model_used": r.model_used,
                }
                for r in rows
            ]

    async def add_feature_sample(
        self, tenant_id: str, features: dict, label: int
    ) -> None:
        async with self._session_factory() as session:
            session.add(
                FeatureSampleRow(tenant_id=tenant_id, features=features, label=label)
            )
            await session.commit()

    async def get_sample_count(self, tenant_id: str) -> int:
        from sqlalchemy import func
        async with self._session_factory() as session:
            result = await session.execute(
                select(func.count()).select_from(FeatureSampleRow).where(
                    FeatureSampleRow.tenant_id == tenant_id
                )
            )
            return result.scalar_one()
