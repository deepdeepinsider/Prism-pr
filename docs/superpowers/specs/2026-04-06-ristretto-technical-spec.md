# Ristretto — Technical Specification
Date: 2026-04-06

## 1. Overview

Ristretto is a PR risk scoring service. When GitHub sends a webhook for a PR `opened` or `synchronize` event, Ristretto computes a risk score (0.0–1.0, levels LOW/MEDIUM/HIGH) based on code change features. Scores are persisted to a database and retrievable via REST API. A background worker mines historical git data to label bug-inducing commits (SZZ algorithm), accumulate training samples, and automatically retrain a per-tenant XGBoost model when sufficient data is available.

---

## 2. Tech Stack

| Layer | Technology |
|---|---|
| API framework | FastAPI + uvicorn |
| Async DB | SQLAlchemy (asyncio) + aiosqlite (SQLite default) |
| Task queue | ARQ (async Redis queue) |
| ML model | XGBoost + SHAP explainability |
| Git mining | PyDriller |
| Bug labeling | SZZ algorithm (custom implementation) |
| Production errors | Sentry API client (with TTL cache) |
| Experiment tracking | MLflow (params + metrics + artifact + Model Registry) |
| Model persistence | Local disk (`./models/{tenant_id}/v{version}/`) + MLflow |
| Config | pydantic-settings (.env file) |
| Testing | pytest + pytest-asyncio + pytest-mock |
| Containerization | Docker + docker-compose (API + ARQ worker + Redis) |

---

## 3. Architecture

### 3.1 Data Flow

```
GitHub Webhook
      │
      ▼
POST /webhook/github
  1. Verify HMAC-SHA256 signature
  2. extract() → base features (additions, deletions, changed_files)
  3. RiskScorer.score() → heuristic or tenant XGBoost model
  4. db.upsert_pr_score() → persist to SQLite
  5. arq_pool.enqueue_job("mine_repository_task", payload) → async queue
  6. Return {risk_score, risk_level, top_factors, model_used}
      │
      ▼ (async, background)
ARQ Worker: mine_repository_task(ctx, payload)
  1. PyDriller: Repository(repo_url) → iterate commits
  2. _extract_from_commit() → CommitFeatures per commit
  3. SZZ: label_dataset() → {sha: is_bug_inducing}
  4. db.add_feature_sample() × N (bulk write)
  5. ModelRegistry.add_sample() → auto-train at min_samples threshold
      ├─ RistrettoTrainer.fit() → RistrettoModel (XGBoost + SHAP)
      ├─ model.save(./models/{tenant_id}/v{version}/)
      └─ MLflow: log_params + log_metrics + log_artifact + register_model (Production)
  6. db.upsert_pr_score() → re-score PR with richer features (update DB)

API Startup (lifespan)
  1. await db.init() → create tables
  2. Scan ./models/{tenant_id}/ → load latest version per tenant
  3. ModelRegistry.register() for each loaded model
```

### 3.2 Multi-Tenant Model Lifecycle

- Each tenant gets an isolated `ModelRegistry` slot
- Models auto-train when `add_sample()` accumulates ≥ `min_samples` (default 50)
- Drift detection: `needs_retrain(tenant_id, recent_accuracy)` triggers retrain if accuracy delta > `retrain_drift_threshold` (default 0.10)
- Model versions stored at `./models/{tenant_id}/v{N}/booster.json` + `explainer.pkl`
- MLflow tracks all versions; production version tagged in Model Registry
- On API startup: scan disk, load latest version per tenant into memory
- Hot-reload: `GET /reload/{tenant_id}` reloads from disk without restart

---

## 4. Module Inventory

### 4.1 Files to Modify

| File | Change |
|---|---|
| `ristretto/api/main.py` | Add FastAPI lifespan (db.init + model scan/load + arq pool init); add `GET /reload/{tenant_id}` |
| `ristretto/api/routers/webhook.py` | Add `db.upsert_pr_score()` after scoring; add `arq_pool.enqueue_job()`; resolve scorer from global ModelRegistry by tenant_id |
| `ristretto/workers/mining_worker.py` | Full implementation: PyDriller clone → CommitFeatures → SZZ → DB bulk write → ModelRegistry samples → auto-train → save local + MLflow |
| `ristretto/core/model/trainer.py` | Wrap `fit()` with `mlflow.start_run()`; log params, logloss metric, artifact, register model |
| `ristretto/core/model/registry.py` | Add `model.save()` call in `_auto_train()`; add `load_from_disk(tenant_id, base_dir)`; add `scan_and_load_all(base_dir)` |
| `ristretto/config.py` | Add `models_dir: str = "./models"`; add `arq_redis_url: str` |

### 4.2 Files Unchanged

`feature_builder.py`, `heuristic.py`, `risk_scorer.py`, `szz_labeler.py`, `sentry_client.py`, `db.py`, `git_miner.py`

---

## 5. API Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/webhook/github` | Receive GitHub PR webhook, score, persist, enqueue mining |
| GET | `/scores/{repo:path}/{pr_number}` | Retrieve stored scores for a PR |
| GET | `/reload/{tenant_id}` | Hot-reload tenant model from disk |
| GET | `/health` | Health check |

---

## 6. Error Handling

| Scenario | Behavior |
|---|---|
| Webhook signature invalid | HTTP 401 |
| DB write fails | HTTP 503 `{"error": "storage unavailable", "code": 503}` |
| ARQ enqueue fails | Log warning, return score anyway (non-blocking) |
| Repo clone fails | Log error, ARQ retries 3× with backoff |
| PyDriller parse error on commit | Skip commit, continue |
| MLflow unreachable | Log warning, save local only, do not abort |
| Model file corrupt at startup | Skip tenant, fall back to heuristic scorer |
| Hot-reload: no model found | HTTP 404 `{"error": "no model found", "code": 404}` |

---

## 7. Configuration (`.env`)

```
GITHUB_APP_ID=
GITHUB_PRIVATE_KEY_PATH=
GITHUB_WEBHOOK_SECRET=

SENTRY_AUTH_TOKEN=
SENTRY_ORG=

DATABASE_URL=sqlite+aiosqlite:///./ristretto.db
REDIS_URL=redis://localhost:6379
MLFLOW_TRACKING_URI=./mlruns
MODELS_DIR=./models

LOG_LEVEL=INFO
MIN_SAMPLES_FOR_ML=50
RETRAIN_DRIFT_THRESHOLD=0.10
SENTRY_CACHE_TTL_SECONDS=300
```

---

## 8. Testing Strategy (Red/Green TDD)

Every feature unit follows: **write failing test → implement minimum → verify green**.

| Scope | Tools | Coverage |
|---|---|---|
| Unit | pytest, pytest-mock | All pure functions; mock PyDriller, MLflow, ARQ |
| Integration | pytest-asyncio, SQLite tmp_path | DB read/write, webhook end-to-end, score persistence |
| Worker | pytest-mock | `mine_repository_task`: mock repo, verify DB writes + MLflow calls |
| Model persistence | tmp_path fixture | `save`/`load` round-trip, `scan_and_load_all` |
| Hot-reload | httpx AsyncClient | `/reload/{tenant_id}` with and without model on disk |

---

## 9. Deployment (docker-compose)

```
api      → FastAPI on :8000
worker   → arq ristretto.workers.mining_worker.WorkerSettings
redis    → redis:7-alpine on :6379
```

Volumes: `./ristretto.db`, `./models/`, `./mlruns/` mounted into containers.
