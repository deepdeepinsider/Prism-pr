# Ristretto Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the Ristretto PR risk scoring service: persist webhook scores to DB, enqueue background mining jobs, implement the full PyDriller mining worker, integrate MLflow experiment tracking, and add per-tenant model disk persistence with hot-reload.

**Architecture:** Webhook handler scores synchronously then enqueues an ARQ job; the worker mines git history with PyDriller, labels commits with SZZ, accumulates samples, auto-trains XGBoost when threshold is reached, saves model to disk and MLflow. API startup loads existing models from disk into memory; a `/reload/{tenant_id}` endpoint reloads on demand.

**Tech Stack:** FastAPI, ARQ, PyDriller, XGBoost, SHAP, MLflow, SQLAlchemy asyncio, aiosqlite, pydantic-settings, pytest, pytest-asyncio, pytest-mock

---

## File Map

| Action | Path | Responsibility |
|---|---|---|
| Modify | `ristretto/config.py` | Add `models_dir`, `arq_redis_url` |
| Modify | `ristretto/api/main.py` | Lifespan: db.init + model scan + arq pool; `/reload/{tenant_id}` |
| Modify | `ristretto/api/routers/webhook.py` | Persist score to DB; enqueue mining job |
| Modify | `ristretto/core/model/registry.py` | `load_from_disk()`, `scan_and_load_all()` in `_auto_train()` save to disk |
| Modify | `ristretto/core/model/trainer.py` | Wrap `fit()` with MLflow run: log params, logloss, artifact, register |
| Modify | `ristretto/workers/mining_worker.py` | Full impl: PyDriller → CommitFeatures → SZZ → DB → registry |
| Modify | `tests/test_api/test_webhook.py` | Add: score persistence test, enqueue test |
| Create | `tests/test_api/test_reload.py` | Hot-reload endpoint tests |
| Modify | `tests/test_model/test_registry.py` | Add: save-to-disk in auto-train, load_from_disk, scan_and_load_all |
| Modify | `tests/test_model/test_trainer.py` | Add: MLflow logging verified via mock |
| Create | `tests/test_workers/test_mining_worker.py` | Full worker: PyDriller mock → DB writes → MLflow calls |
| Create | `tests/test_workers/__init__.py` | Empty |

---

### Task 1: Add `models_dir` and `arq_redis_url` to config

**Files:**
- Modify: `ristretto/config.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_storage/test_db.py` (top of file, standalone):

```python
def test_settings_has_models_dir():
    from ristretto.config import settings
    assert hasattr(settings, "models_dir")
    assert isinstance(settings.models_dir, str)

def test_settings_has_arq_redis_url():
    from ristretto.config import settings
    assert hasattr(settings, "arq_redis_url")
    assert isinstance(settings.arq_redis_url, str)
```

- [ ] **Step 2: Run to verify failure**

```
pytest tests/test_storage/test_db.py::test_settings_has_models_dir tests/test_storage/test_db.py::test_settings_has_arq_redis_url -v
```

Expected: FAIL — `AttributeError: 'Settings' object has no attribute 'models_dir'`

- [ ] **Step 3: Implement**

Replace `ristretto/config.py` with:

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    github_app_id: str = ""
    github_private_key_path: str = ""
    github_webhook_secret: str = ""

    sentry_auth_token: str = ""
    sentry_org: str = ""

    database_url: str = "sqlite+aiosqlite:///./ristretto.db"
    redis_url: str = "redis://localhost:6379"
    mlflow_tracking_uri: str = "./mlruns"
    models_dir: str = "./models"
    arq_redis_url: str = "redis://localhost:6379"

    log_level: str = "INFO"
    min_samples_for_ml: int = 50
    retrain_drift_threshold: float = 0.10
    sentry_cache_ttl_seconds: int = 300


settings = Settings()
```

- [ ] **Step 4: Run to verify pass**

```
pytest tests/test_storage/test_db.py::test_settings_has_models_dir tests/test_storage/test_db.py::test_settings_has_arq_redis_url -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add ristretto/config.py tests/test_storage/test_db.py
git commit -m "feat: add models_dir and arq_redis_url to settings"
```

---

### Task 2: ModelRegistry — save to disk on auto-train + load_from_disk + scan_and_load_all

**Files:**
- Modify: `ristretto/core/model/registry.py`
- Modify: `tests/test_model/test_registry.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_model/test_registry.py`:

```python
import tempfile
from pathlib import Path


def test_auto_train_saves_model_to_disk(tmp_path):
    registry = ModelRegistry(min_samples=10, models_dir=str(tmp_path))
    for i in range(10):
        registry.add_sample("tenant_disk", make_features(i), i % 2)
    model_path = tmp_path / "tenant_disk"
    assert model_path.exists()
    versions = list(model_path.iterdir())
    assert len(versions) >= 1


def test_load_from_disk(tmp_path):
    registry = ModelRegistry(min_samples=10, models_dir=str(tmp_path))
    for i in range(10):
        registry.add_sample("t_load", make_features(i), i % 2)

    registry2 = ModelRegistry(models_dir=str(tmp_path))
    registry2.load_from_disk("t_load")
    assert registry2.get_model("t_load") is not None


def test_load_from_disk_missing_tenant(tmp_path):
    registry = ModelRegistry(models_dir=str(tmp_path))
    registry.load_from_disk("nonexistent")
    assert registry.get_model("nonexistent") is None


def test_scan_and_load_all(tmp_path):
    registry = ModelRegistry(min_samples=10, models_dir=str(tmp_path))
    for i in range(10):
        registry.add_sample("ta", make_features(i), i % 2)
    for i in range(10):
        registry.add_sample("tb", make_features(i), i % 2)

    registry2 = ModelRegistry(models_dir=str(tmp_path))
    registry2.scan_and_load_all()
    assert registry2.get_model("ta") is not None
    assert registry2.get_model("tb") is not None
```

- [ ] **Step 2: Run to verify failure**

```
pytest tests/test_model/test_registry.py::test_auto_train_saves_model_to_disk tests/test_model/test_registry.py::test_load_from_disk tests/test_model/test_registry.py::test_scan_and_load_all -v
```

Expected: FAIL — `TypeError: ModelRegistry.__init__() got unexpected keyword argument 'models_dir'`

- [ ] **Step 3: Implement**

Replace `ristretto/core/model/registry.py` with:

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ristretto.core.model.trainer import FEATURE_COLS, RistrettoModel, RistrettoTrainer

MIN_SAMPLES = 50


@dataclass
class ModelMeta:
    tenant_id: str
    version: int = 0
    accuracy: float = 0.0
    sample_count: int = 0


class ModelRegistry:
    def __init__(
        self,
        min_samples: int = MIN_SAMPLES,
        drift_threshold: float = 0.10,
        models_dir: str = "./models",
    ):
        self._models: dict[str, RistrettoModel] = {}
        self._meta: dict[str, ModelMeta] = {}
        self._samples: dict[str, list[tuple[dict, int]]] = {}
        self._min_samples = min_samples
        self._drift_threshold = drift_threshold
        self._models_dir = Path(models_dir)

    def get_model(self, tenant_id: str) -> RistrettoModel | None:
        return self._models.get(tenant_id)

    def register(self, model: RistrettoModel, meta: ModelMeta) -> None:
        self._models[meta.tenant_id] = model
        self._meta[meta.tenant_id] = meta

    def needs_retrain(self, tenant_id: str, recent_accuracy: float) -> bool:
        meta = self._meta.get(tenant_id)
        if meta is None:
            return False
        drift = abs(meta.accuracy - recent_accuracy)
        return drift > self._drift_threshold

    def add_sample(self, tenant_id: str, features: dict[str, float], label: int) -> None:
        if tenant_id not in self._samples:
            self._samples[tenant_id] = []
        self._samples[tenant_id].append((features, label))
        if len(self._samples[tenant_id]) >= self._min_samples:
            self._auto_train(tenant_id)

    def _auto_train(self, tenant_id: str) -> None:
        samples = self._samples.get(tenant_id, [])
        if not samples:
            return

        X = np.array(
            [[s[0].get(c, 0.0) for c in FEATURE_COLS] for s in samples],
            dtype=np.float32,
        )
        y = np.array([s[1] for s in samples], dtype=np.float32)

        trainer = RistrettoTrainer()
        model = trainer.fit(X, y)

        version = (self._meta.get(tenant_id, ModelMeta(tenant_id)).version or 0) + 1
        meta = ModelMeta(
            tenant_id=tenant_id,
            version=version,
            accuracy=0.0,
            sample_count=len(samples),
        )
        self.register(model, meta)

        save_path = self._models_dir / tenant_id / f"v{version}"
        model.save(save_path)

    def load_from_disk(self, tenant_id: str) -> None:
        tenant_dir = self._models_dir / tenant_id
        if not tenant_dir.exists():
            return
        versions = sorted(tenant_dir.iterdir(), key=lambda p: p.name)
        if not versions:
            return
        latest = versions[-1]
        try:
            model = RistrettoModel.load(latest)
        except Exception:
            return
        version_num = int(latest.name.lstrip("v")) if latest.name.startswith("v") else 0
        meta = ModelMeta(tenant_id=tenant_id, version=version_num)
        self.register(model, meta)

    def scan_and_load_all(self) -> None:
        if not self._models_dir.exists():
            return
        for tenant_dir in self._models_dir.iterdir():
            if tenant_dir.is_dir():
                self.load_from_disk(tenant_dir.name)
```

- [ ] **Step 4: Run to verify pass**

```
pytest tests/test_model/test_registry.py -v
```

Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ristretto/core/model/registry.py tests/test_model/test_registry.py
git commit -m "feat: registry saves model to disk on auto-train, adds load_from_disk and scan_and_load_all"
```

---

### Task 3: MLflow integration in RistrettoTrainer.fit()

**Files:**
- Modify: `ristretto/core/model/trainer.py`
- Modify: `tests/test_model/test_trainer.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_model/test_trainer.py`:

```python
from unittest.mock import patch, MagicMock


def test_mlflow_logs_params_and_metrics(tmp_path):
    X, y = make_training_data(60)
    trainer = RistrettoTrainer(n_estimators=10, max_depth=3)

    mock_run = MagicMock()
    mock_run.__enter__ = MagicMock(return_value=mock_run)
    mock_run.__exit__ = MagicMock(return_value=False)

    with patch("ristretto.core.model.trainer.mlflow") as mock_mlflow:
        mock_mlflow.start_run.return_value = mock_run
        trainer.fit(X, y)

        mock_mlflow.log_params.assert_called_once()
        params = mock_mlflow.log_params.call_args[0][0]
        assert params["n_estimators"] == 10
        assert params["max_depth"] == 3

        mock_mlflow.log_metric.assert_called()


def test_mlflow_registers_model(tmp_path):
    X, y = make_training_data(60)
    trainer = RistrettoTrainer()

    mock_run = MagicMock()
    mock_run.__enter__ = MagicMock(return_value=mock_run)
    mock_run.__exit__ = MagicMock(return_value=False)
    mock_run.info = MagicMock()
    mock_run.info.run_id = "test-run-id"

    with patch("ristretto.core.model.trainer.mlflow") as mock_mlflow:
        mock_mlflow.start_run.return_value = mock_run
        mock_mlflow.get_tracking_uri.return_value = str(tmp_path)
        trainer.fit(X, y, tenant_id="tenant_mlflow", model_dir=str(tmp_path / "model"))

        mock_mlflow.register_model.assert_called_once()
```

- [ ] **Step 2: Run to verify failure**

```
pytest tests/test_model/test_trainer.py::test_mlflow_logs_params_and_metrics tests/test_model/test_trainer.py::test_mlflow_registers_model -v
```

Expected: FAIL — `TypeError: fit() got unexpected keyword argument 'tenant_id'`

- [ ] **Step 3: Implement**

Replace `ristretto/core/model/trainer.py` with:

```python
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import shap
import xgboost as xgb

FEATURE_COLS = [
    "lines_added",
    "lines_deleted",
    "churn",
    "files_changed_count",
    "entropy",
    "author_experience",
    "max_file_defect_density",
    "mean_file_defect_density",
    "max_service_error_rate",
]


@dataclass
class Explanation:
    raw_score: float
    base_value: float
    top_factors: list[tuple[str, float]]
    shap_values: list[float]


class RistrettoModel:
    def __init__(self, booster: xgb.Booster, explainer: shap.TreeExplainer | None = None):
        self._booster = booster
        self._explainer = explainer

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        dmat = xgb.DMatrix(X, feature_names=FEATURE_COLS)
        return self._booster.predict(dmat)

    def explain(self, sample: dict[str, float]) -> Explanation:
        X = np.array([[sample.get(c, 0.0) for c in FEATURE_COLS]], dtype=np.float32)
        score = float(self.predict_proba(X)[0])

        if self._explainer is None:
            return Explanation(
                raw_score=score,
                base_value=0.5,
                top_factors=[],
                shap_values=[0.0] * len(FEATURE_COLS),
            )

        shap_vals = self._explainer.shap_values(X)
        if isinstance(shap_vals, list):
            shap_arr = shap_vals[0][0]
        else:
            shap_arr = shap_vals[0]

        base_value = float(self._explainer.expected_value)
        if isinstance(self._explainer.expected_value, (list, np.ndarray)):
            base_value = float(self._explainer.expected_value[0])

        pairs = sorted(
            zip(FEATURE_COLS, shap_arr.tolist()),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        return Explanation(
            raw_score=score,
            base_value=base_value,
            top_factors=pairs[:5],
            shap_values=shap_arr.tolist(),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._booster.save_model(str(path / "booster.json"))
        with open(path / "explainer.pkl", "wb") as f:
            pickle.dump(self._explainer, f)

    @classmethod
    def load(cls, path: str | Path) -> "RistrettoModel":
        path = Path(path)
        booster = xgb.Booster()
        booster.load_model(str(path / "booster.json"))
        explainer_path = path / "explainer.pkl"
        explainer = None
        if explainer_path.exists():
            with open(explainer_path, "rb") as f:
                explainer = pickle.load(f)
        return cls(booster, explainer)


class RistrettoTrainer:
    def __init__(self, n_estimators: int = 100, max_depth: int = 4):
        self._n_estimators = n_estimators
        self._max_depth = max_depth

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        tenant_id: str = "default",
        model_dir: str | None = None,
    ) -> RistrettoModel:
        pos = int(np.sum(y))
        neg = len(y) - pos
        scale_pos_weight = neg / pos if pos > 0 else 1.0

        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": self._max_depth,
            "scale_pos_weight": scale_pos_weight,
            "seed": 42,
        }

        dmat = xgb.DMatrix(X, label=y, feature_names=FEATURE_COLS)

        evals_result: dict = {}
        with mlflow.start_run(nested=True) as run:
            mlflow.log_params({
                "n_estimators": self._n_estimators,
                "max_depth": self._max_depth,
                "scale_pos_weight": round(scale_pos_weight, 4),
                "tenant_id": tenant_id,
            })

            booster = xgb.train(
                params,
                dmat,
                num_boost_round=self._n_estimators,
                evals=[(dmat, "train")],
                evals_result=evals_result,
                verbose_eval=False,
            )

            final_logloss = evals_result.get("train", {}).get("logloss", [None])[-1]
            if final_logloss is not None:
                mlflow.log_metric("train_logloss", final_logloss)

            try:
                explainer = shap.TreeExplainer(booster)
            except Exception:
                explainer = None

            model = RistrettoModel(booster, explainer)

            if model_dir is not None:
                save_path = Path(model_dir)
                model.save(save_path)
                artifact_uri = f"runs:/{run.info.run_id}/model"
                mlflow.log_artifacts(str(save_path), artifact_path="model")
                mlflow.register_model(artifact_uri, f"ristretto-{tenant_id}")

        return model
```

- [ ] **Step 4: Run to verify pass**

```
pytest tests/test_model/test_trainer.py -v
```

Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ristretto/core/model/trainer.py tests/test_model/test_trainer.py
git commit -m "feat: integrate MLflow into RistrettoTrainer.fit() — log params, logloss, artifact, register model"
```

---

### Task 4: Webhook — persist score to DB + enqueue mining job

**Files:**
- Modify: `ristretto/api/routers/webhook.py`
- Modify: `tests/test_api/test_webhook.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_api/test_webhook.py`:

```python
from unittest.mock import AsyncMock, patch, MagicMock


async def test_pr_score_persisted_to_db(pr_opened_payload):
    with patch("ristretto.api.routers.webhook._get_db") as mock_get_db, \
         patch("ristretto.api.routers.webhook._get_arq_pool", return_value=None):
        mock_db = AsyncMock()
        mock_get_db.return_value = mock_db

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/webhook/github",
                content=json.dumps(pr_opened_payload),
                headers={"x-github-event": "pull_request", "content-type": "application/json"},
            )

        assert resp.status_code == 200
        mock_db.upsert_pr_score.assert_awaited_once()
        call_kwargs = mock_db.upsert_pr_score.call_args.kwargs
        assert call_kwargs["pr_number"] == 42
        assert call_kwargs["repo"] == "org/repo"
        assert 0.0 <= call_kwargs["score"] <= 1.0


async def test_mining_job_enqueued_on_pr(pr_opened_payload):
    with patch("ristretto.api.routers.webhook._get_db") as mock_get_db, \
         patch("ristretto.api.routers.webhook._get_arq_pool") as mock_get_pool:
        mock_get_db.return_value = AsyncMock()
        mock_pool = AsyncMock()
        mock_get_pool.return_value = mock_pool

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/webhook/github",
                content=json.dumps(pr_opened_payload),
                headers={"x-github-event": "pull_request", "content-type": "application/json"},
            )

        assert resp.status_code == 200
        mock_pool.enqueue_job.assert_awaited_once_with(
            "mine_repository_task",
            {
                "repo": "org/repo",
                "pr_number": 42,
                "tenant_id": "default",
            },
        )
```

- [ ] **Step 2: Run to verify failure**

```
pytest tests/test_api/test_webhook.py::test_pr_score_persisted_to_db tests/test_api/test_webhook.py::test_mining_job_enqueued_on_pr -v
```

Expected: FAIL — `AssertionError: Expected 'upsert_pr_score' to have been awaited once`

- [ ] **Step 3: Implement**

Replace `ristretto/api/routers/webhook.py` with:

```python
from __future__ import annotations

import json
import hmac
import hashlib
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request, BackgroundTasks

from ristretto.config import settings
from ristretto.core.features.feature_builder import extract
from ristretto.core.scorer.risk_scorer import RiskScorer
from ristretto.core.storage.db import RistrettoDB

router = APIRouter(prefix="/webhook", tags=["webhook"])

_scorer = RiskScorer()
_db: RistrettoDB | None = None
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
        await pool.enqueue_job(
            "mine_repository_task",
            {
                "repo": repo,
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
```

- [ ] **Step 4: Run to verify pass**

```
pytest tests/test_api/test_webhook.py -v
```

Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ristretto/api/routers/webhook.py tests/test_api/test_webhook.py
git commit -m "feat: webhook persists score to DB and enqueues mining job"
```

---

### Task 5: FastAPI lifespan — DB init + model scan + arq pool + /reload endpoint

**Files:**
- Modify: `ristretto/api/main.py`
- Create: `tests/test_api/test_reload.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_api/test_reload.py`:

```python
import pytest
from pathlib import Path
from unittest.mock import patch, AsyncMock, MagicMock
from httpx import AsyncClient, ASGITransport
from ristretto.api.main import app


async def test_reload_returns_404_when_no_model(tmp_path):
    with patch("ristretto.api.main._registry") as mock_registry:
        mock_registry.load_from_disk = MagicMock()
        mock_registry.get_model.return_value = None

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/reload/no_such_tenant")

    assert resp.status_code == 404
    assert resp.json()["code"] == 404


async def test_reload_returns_200_when_model_loaded(tmp_path):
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
```

- [ ] **Step 2: Run to verify failure**

```
pytest tests/test_api/test_reload.py -v
```

Expected: FAIL — `404 Not Found` on `/reload/...` (route does not exist)

- [ ] **Step 3: Implement**

Replace `ristretto/api/main.py` with:

```python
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
    pass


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
```

- [ ] **Step 4: Run to verify pass**

```
pytest tests/test_api/test_reload.py tests/test_api/test_webhook.py -v
```

Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ristretto/api/main.py tests/test_api/test_reload.py
git commit -m "feat: add lifespan (db init, model scan, arq pool) and /reload/{tenant_id} endpoint"
```

---

### Task 6: Full mining worker implementation

**Files:**
- Modify: `ristretto/workers/mining_worker.py`
- Create: `tests/test_workers/__init__.py`
- Create: `tests/test_workers/test_mining_worker.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_workers/__init__.py` (empty).

Create `tests/test_workers/test_mining_worker.py`:

```python
import pytest
from unittest.mock import AsyncMock, MagicMock, patch, call
from ristretto.workers.mining_worker import mine_repository_task


def make_mock_commit(sha: str, author: str, added: int, deleted: int, files: list[str], is_bug: bool = False):
    mod = MagicMock()
    mod.new_path = files[0] if files else "src/a.py"
    mod.old_path = files[0] if files else "src/a.py"
    mod.added_lines = added
    mod.deleted_lines = deleted

    commit = MagicMock()
    commit.hash = sha
    commit.author = MagicMock()
    commit.author.name = author
    commit.modified_files = [mod]
    commit.parents = ["parent"]
    msg = "fix: bug" if is_bug else "add feature"
    commit.msg = msg
    return commit


async def test_mining_worker_calls_db_add_feature_sample():
    commits = [
        make_mock_commit("sha1", "alice", 100, 20, ["src/a.py"], is_bug=False),
        make_mock_commit("sha2", "bob", 50, 10, ["src/b.py"], is_bug=True),
    ]

    mock_db = AsyncMock()
    mock_registry = MagicMock()

    ctx = {"db": mock_db, "registry": mock_registry}
    payload = {
        "repo": "org/repo",
        "pr_number": 1,
        "tenant_id": "t1",
        "repo_url": "https://github.com/org/repo",
    }

    with patch("ristretto.workers.mining_worker.Repository") as MockRepo:
        MockRepo.return_value.__iter__ = MagicMock(return_value=iter(commits))
        result = await mine_repository_task(ctx, payload)

    assert result["status"] == "completed"
    assert mock_db.add_feature_sample.await_count == 2


async def test_mining_worker_adds_samples_to_registry():
    commits = [make_mock_commit("sha1", "alice", 10, 5, ["src/x.py"])]

    mock_db = AsyncMock()
    mock_registry = MagicMock()

    ctx = {"db": mock_db, "registry": mock_registry}
    payload = {
        "repo": "org/repo",
        "pr_number": 2,
        "tenant_id": "t2",
        "repo_url": "https://github.com/org/repo",
    }

    with patch("ristretto.workers.mining_worker.Repository") as MockRepo:
        MockRepo.return_value.__iter__ = MagicMock(return_value=iter(commits))
        await mine_repository_task(ctx, payload)

    mock_registry.add_sample.assert_called_once()
    call_args = mock_registry.add_sample.call_args
    assert call_args[0][0] == "t2"
    assert isinstance(call_args[0][1], dict)
    assert call_args[0][2] in (0, 1)


async def test_mining_worker_handles_clone_error():
    mock_db = AsyncMock()
    mock_registry = MagicMock()
    ctx = {"db": mock_db, "registry": mock_registry}
    payload = {
        "repo": "org/repo",
        "pr_number": 3,
        "tenant_id": "t3",
        "repo_url": "https://github.com/org/repo",
    }

    with patch("ristretto.workers.mining_worker.Repository", side_effect=Exception("clone failed")):
        result = await mine_repository_task(ctx, payload)

    assert result["status"] == "error"
    assert "clone failed" in result["error"]


async def test_mining_worker_skips_bad_commit():
    good = make_mock_commit("sha_good", "alice", 10, 5, ["src/a.py"])
    bad = MagicMock()
    bad.hash = "sha_bad"
    bad.author = MagicMock()
    bad.author.name = "bob"
    bad.modified_files = MagicMock(side_effect=Exception("parse error"))
    bad.parents = ["p"]
    bad.msg = "add feature"

    mock_db = AsyncMock()
    mock_registry = MagicMock()
    ctx = {"db": mock_db, "registry": mock_registry}
    payload = {
        "repo": "org/repo",
        "pr_number": 4,
        "tenant_id": "t4",
        "repo_url": "https://github.com/org/repo",
    }

    with patch("ristretto.workers.mining_worker.Repository") as MockRepo:
        MockRepo.return_value.__iter__ = MagicMock(return_value=iter([bad, good]))
        result = await mine_repository_task(ctx, payload)

    assert result["status"] == "completed"
    assert mock_db.add_feature_sample.await_count == 1
```

- [ ] **Step 2: Run to verify failure**

```
pytest tests/test_workers/test_mining_worker.py -v
```

Expected: FAIL — `ImportError` or assertions fail because worker is a stub

- [ ] **Step 3: Implement**

Replace `ristretto/workers/mining_worker.py` with:

```python
from __future__ import annotations

import logging
from typing import Any

from pydriller import Repository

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


class WorkerSettings:
    functions = [mine_repository_task]
    redis_settings = None  # set via env at runtime
```

- [ ] **Step 4: Run to verify pass**

```
pytest tests/test_workers/test_mining_worker.py -v
```

Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add ristretto/workers/mining_worker.py tests/test_workers/__init__.py tests/test_workers/test_mining_worker.py
git commit -m "feat: implement full mining worker — PyDriller → CommitFeatures → SZZ → DB + registry samples"
```

---

### Task 7: Wire WorkerSettings Redis + ctx with db and registry

**Files:**
- Modify: `ristretto/workers/mining_worker.py`
- Modify: `tests/test_workers/test_mining_worker.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_workers/test_mining_worker.py`:

```python
def test_worker_settings_has_redis_settings():
    from ristretto.workers.mining_worker import WorkerSettings
    assert WorkerSettings.redis_settings is not None


def test_worker_settings_on_startup_defined():
    from ristretto.workers.mining_worker import WorkerSettings
    assert hasattr(WorkerSettings, "on_startup")
```

- [ ] **Step 2: Run to verify failure**

```
pytest tests/test_workers/test_mining_worker.py::test_worker_settings_has_redis_settings tests/test_workers/test_mining_worker.py::test_worker_settings_on_startup_defined -v
```

Expected: FAIL — `AssertionError: assert None is not None`

- [ ] **Step 3: Implement**

Replace the `WorkerSettings` class at the bottom of `ristretto/workers/mining_worker.py` with:

```python
from arq.connections import RedisSettings as ArqRedisSettings
from ristretto.config import settings as app_settings
from ristretto.core.model.registry import ModelRegistry
from ristretto.core.storage.db import RistrettoDB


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
```

- [ ] **Step 4: Run to verify pass**

```
pytest tests/test_workers/test_mining_worker.py -v
```

Expected: all PASS

- [ ] **Step 5: Run full test suite**

```
pytest --tb=short -q
```

Expected: all PASS (or pre-existing failures only)

- [ ] **Step 6: Commit**

```bash
git add ristretto/workers/mining_worker.py tests/test_workers/test_mining_worker.py
git commit -m "feat: wire WorkerSettings with Redis config and on_startup for db + registry context"
```

---

### Task 8: Full regression — run all tests + fix any breakage

**Files:** whichever fail

- [ ] **Step 1: Run full suite**

```
pytest -v --tb=short
```

- [ ] **Step 2: Fix any failures**

For each failure, apply the minimal fix. Do not refactor passing tests.

- [ ] **Step 3: Run again to confirm green**

```
pytest -v --tb=short
```

Expected: all PASS

- [ ] **Step 4: Commit**

```bash
git add -u
git commit -m "fix: resolve any regressions from completion tasks"
```
