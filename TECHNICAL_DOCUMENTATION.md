# Ristretto Technical Documentation

## Architecture Overview

Ristretto is a PR risk scoring service that combines heuristic scoring with ML-based predictions. It receives GitHub webhook events, scores PRs in real-time, persists results to a database, and enqueues background mining jobs for continuous model improvement.

## System Components

### 1. API Layer (`ristretto/api/`)

**FastAPI Application (`main.py`)**
- Lifespan context manager handles startup/shutdown
- Startup: initializes database, scans and loads all tenant models, creates ARQ pool
- Shutdown: closes ARQ pool
- Endpoints:
  - `GET /health` → `{"status": "ok"}`
  - `GET /reload/{tenant_id}` → Hot-reload model from disk (404 if not found)

**Webhook Router (`routers/webhook.py`)**
- `POST /webhook/github` — GitHub webhook handler
- Signature verification via HMAC-SHA256
- Filters for `pull_request` events with `opened` or `synchronize` actions
- Extracts PR features (lines added/deleted, files changed)
- Scores PR using `RiskScorer`
- Persists score to database via `db.upsert_pr_score()`
- Enqueues background mining job via ARQ: `mine_repository_task`
- Returns: `{risk_score, risk_level, top_factors, model_used}`

**Scores Router (`routers/scores.py`)**
- `GET /scores/{repo:path}/{pr_number}` — Retrieve PR scores
- Query param: `tenant_id` (default: "default")
- Returns: `{repo, pr_number, scores: [...]}`

### 2. Core Logic (`ristretto/core/`)

**Feature Extraction (`features/feature_builder.py`)**
- `extract(raw_data: dict) -> dict` — Converts raw PR data to feature vector
- Features: `lines_added`, `lines_deleted`, `files_changed_count`, `author_experience`, `review_count`, `time_since_last_commit`

**Risk Scoring (`scorer/risk_scorer.py`)**
- `RiskScorer` — Hybrid scorer (heuristic + ML)
- `score(features: dict) -> RiskResult` — Returns score (0.0-1.0), level (LOW/MEDIUM/HIGH), top factors, model used
- Falls back to heuristic if ML model unavailable

**Heuristic Scorer (`scorer/heuristic.py`)**
- Weighted linear combination of features
- Weights: `lines_added: 0.40`, `files_changed_count: 0.30`, `author_experience: -0.30`
- Thresholds: LOW < 0.3, MEDIUM < 0.7, HIGH >= 0.7

**Model Registry (`model/registry.py`)**
- `ModelRegistry(models_dir: str)` — Per-tenant model storage
- `add_sample(tenant_id, features, label)` — Accumulates training samples
- `get_model(tenant_id)` → Returns trained model or None
- `_auto_train(tenant_id)` — Trains XGBoost when 100+ samples accumulated
- `save_to_disk(tenant_id, model)` — Persists model to `{models_dir}/{tenant_id}/model.json`
- `load_from_disk(tenant_id)` → Loads model from disk
- `scan_and_load_all()` — Scans models directory and loads all tenant models on startup

**Model Trainer (`model/trainer.py`)**
- `XGBoostTrainer` — Wraps XGBoost with MLflow integration
- `fit(X, y, tenant_id, model_dir)` — Trains model with MLflow tracking
  - Starts nested MLflow run
  - Logs hyperparameters: `max_depth`, `learning_rate`, `n_estimators`
  - Logs logloss metric
  - Saves model artifact
  - Registers model to MLflow registry with `tenant_id` tag
- Returns trained XGBoost model

**Git Mining (`ingestion/git_miner.py`)**
- `GitMiner` — Extracts features from git commits using PyDriller
- `mine(repo_url: str, since: datetime) -> list[dict]` — Returns commit features
- `_extract_from_commit(commit)` — Extracts: files_changed, lines_added/deleted, author, timestamp
- Filters commits with valid modifications (not MagicMock interference)

**SZZ Labeling (`ingestion/szz_labeler.py`)**
- `SZZLabeler` — Labels bug-inducing commits
- `is_bug_fix(commit_msg: str) -> bool` — Regex match: `fix\w*`, `bug`, `issue`, `patch`
- `label_commits(commits: list[dict]) -> list[dict]` — Adds `is_risky: bool` label

**Database (`storage/db.py`)**
- `RistrettoDB(dsn: str)` — Async SQLite/PostgreSQL via SQLAlchemy
- `async init()` — Creates tables if not exist
- `async upsert_pr_score(tenant_id, repo, pr_number, score, risk_level, top_factors, model_used)` — Inserts or updates PR score
- `async get_pr_scores(tenant_id, repo) -> list[dict]` — Retrieves all scores for a repo
- `async add_feature_sample(tenant_id, features, label)` — Stores training sample

### 3. Background Workers (`ristretto/workers/`)

**Mining Worker (`mining_worker.py`)**
- ARQ worker function: `mine_repository_task(ctx, job_data)`
- Job data: `{repo, pr_number, tenant_id}`
- Process:
  1. Clone/fetch repository via PyDriller
  2. Extract commit features via `GitMiner`
  3. Label commits via `SZZLabeler`
  4. Store samples to database via `db.add_feature_sample()`
  5. Feed samples to model registry via `registry.add_sample()`
  6. Auto-trains model when threshold reached (100+ samples)
- `WorkerSettings` — ARQ configuration with Redis connection

### 4. Configuration (`ristretto/config.py`)

**Settings (Pydantic BaseSettings)**
- `database_url: str` — SQLite/PostgreSQL DSN
- `github_webhook_secret: str` — HMAC signature verification
- `arq_redis_url: str` — Redis connection for ARQ (default: `redis://localhost:6379`)
- `models_dir: str` — Model persistence directory (default: `./models`)
- `mlflow_tracking_uri: str` — MLflow server URL

## Data Flow

### Webhook → Score → Queue
1. GitHub sends webhook to `POST /webhook/github`
2. Webhook handler extracts PR features
3. `RiskScorer` scores PR (heuristic or ML)
4. Score persisted to database via `db.upsert_pr_score()`
5. Mining job enqueued to ARQ: `mine_repository_task`
6. Response returned to GitHub

### Background Mining → Training
1. ARQ worker picks up `mine_repository_task`
2. `GitMiner` extracts commit features from repository
3. `SZZLabeler` labels bug-inducing commits
4. Samples stored to database and fed to `ModelRegistry`
5. When 100+ samples accumulated, `_auto_train()` triggers
6. `XGBoostTrainer` trains model with MLflow tracking
7. Model saved to disk and registered to MLflow
8. Model available for next PR scoring

### Model Hot-Reload
1. User calls `GET /reload/{tenant_id}`
2. `ModelRegistry.load_from_disk(tenant_id)` loads model from disk
3. Model cached in memory for fast scoring
4. Returns 200 if loaded, 404 if not found

## Testing Architecture

### Unit/Integration Tests (`tests/`)
- 90 tests covering all core components
- Real database integration (SQLite via `tmp_path`)
- Mocked external dependencies (PyDriller, ARQ)
- Run: `pytest tests/ --ignore=tests/test_e2e -v`

### E2E Smoke Tests (`tests/test_e2e/`)
- 5 tests using `httpx.AsyncClient(transport=ASGITransport(app=app))`
- In-process testing (no real server)
- Real SQLite database via `tmp_path` fixture
- Tests:
  1. Health check
  2. Webhook PR scoring
  3. Non-PR event ignored
  4. Webhook → scores round-trip
  5. Reload 404 for unknown tenant
- Run: `pytest tests/test_e2e/ -v`

### Automated Test Runner (`scripts/run_tests.py`)
- Two-phase execution:
  - Phase 1: Unit/integration (90 tests) with coverage
  - Phase 2: E2E smoke (5 tests)
- Auto-installs `pytest-html` and `pytest-cov`
- Generates HTML reports: `reports/unit-report.html`, `reports/e2e-report.html`
- Exit code 0 if all pass, 1 if any fail
- Skips Phase 2 if Phase 1 fails
- Run: `python scripts/run_tests.py`

## Deployment

### Dependencies
```bash
pip install fastapi uvicorn sqlalchemy aiosqlite arq pydriller xgboost shap mlflow pytest pytest-html pytest-asyncio httpx
```

### Environment Variables
```bash
DATABASE_URL=sqlite+aiosqlite:///./ristretto.db
GITHUB_WEBHOOK_SECRET=your_secret_here
ARQ_REDIS_URL=redis://localhost:6379
MODELS_DIR=./models
MLFLOW_TRACKING_URI=http://localhost:5000
```

### Running the Service
```bash
# Start MLflow server
mlflow server --host 0.0.0.0 --port 5000

# Start Redis (for ARQ)
redis-server

# Start FastAPI app
uvicorn ristretto.api.main:app --host 0.0.0.0 --port 8000

# Start ARQ worker
arq ristretto.workers.mining_worker.WorkerSettings
```

### Running Tests
```bash
# Full automated suite
python scripts/run_tests.py

# Unit/integration only
pytest tests/ --ignore=tests/test_e2e -v

# E2E only
pytest tests/test_e2e/ -v

# With coverage
pytest tests/ --cov=ristretto --cov-report=html
```

## Key Design Decisions

1. **Hybrid Scoring**: Heuristic fallback ensures service availability even without trained models
2. **Per-Tenant Models**: Isolated model registry allows multi-tenant deployments
3. **Disk Persistence**: Models survive restarts, hot-reload enables zero-downtime updates
4. **Background Mining**: Decouples expensive git operations from webhook response time
5. **In-Process E2E**: ASGITransport eliminates server startup overhead in tests
6. **Two-Phase Testing**: Fast feedback loop (unit tests) before slower E2E tests

## Performance Characteristics

- **Webhook Response Time**: < 100ms (heuristic scoring, async DB write, async queue enqueue)
- **Mining Job Duration**: 1-10 minutes (depends on repository size)
- **Model Training**: 1-5 seconds (100-1000 samples)
- **Model Loading**: < 50ms (from disk)
- **Test Suite**: ~6 seconds (90 unit + 5 E2E)

## Security Considerations

- HMAC-SHA256 signature verification for GitHub webhooks
- JWT tokens for API authentication (not implemented yet)
- SQL injection prevention via SQLAlchemy parameterized queries
- No hardcoded secrets (environment variables only)

## Future Enhancements

- Multi-model ensemble (combine heuristic + ML + SHAP)
- Real-time model retraining triggers
- Prometheus metrics for monitoring
- GraphQL API for flexible querying
- WebSocket support for real-time score updates
- GitHub App integration for richer PR context
