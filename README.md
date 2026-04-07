# Prism — PR Risk Scoring

> Automatically score Pull Request risk using machine learning, so your team reviews the right PRs first.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-95%20passing-brightgreen.svg)](#testing)

---

## What It Does

Prism connects to your GitHub via webhooks and returns a risk score (0–100) within 100ms for every PR. It learns from your repository's git history in the background, progressively improving accuracy over time.

```
PR opened → Webhook → Risk Score (< 100ms)
                           ↓
                    Background Mining
                           ↓
              PyDriller mines git history
                           ↓
              SZZ labels bug-inducing commits
                           ↓
          50+ samples → Auto-train XGBoost model
                           ↓
              Next PR uses ML model (more accurate)
```

**Risk levels:** `LOW` · `MEDIUM` · `HIGH`  
**Explainability:** SHAP values show exactly which factors drove the score  
**Multi-tenant:** Isolated models and data per team

---

## Quick Start

### 1. Install

```bash
pip install -e .
```

### 2. Try the local demo (no server needed)

```bash
python demo_simple.py
```

### 3. Run the full system

```bash
# Terminal 1 — API server
uvicorn prism.api.main:app --reload

# Terminal 2 — Background worker
arq prism.workers.mining_worker.WorkerSettings

# Terminal 3 — Send a test webhook
python demo.py
```

### 4. Open the interactive demo

Open `demo.html` in your browser for a visual walkthrough.

---

## API

### `POST /webhook/github`

Receive a GitHub PR webhook, return a risk score immediately.

**Request:**
```json
{
  "action": "opened",
  "pull_request": {
    "number": 42,
    "additions": 850,
    "deletions": 120,
    "changed_files": 18
  },
  "repository": {
    "full_name": "org/repo",
    "clone_url": "https://github.com/org/repo.git"
  }
}
```

**Response:**
```json
{
  "risk_score": 0.75,
  "risk_level": "HIGH",
  "top_factors": [
    ["churn", 0.25],
    ["files_changed_count", 0.15],
    ["entropy", 0.10]
  ],
  "model_used": "xgboost"
}
```

### `GET /scores/{repo}/{pr_number}`

Retrieve historical scores for a PR.

### `GET /reload/{tenant_id}`

Hot-reload a model from disk without restarting the server.

### `GET /health`

Health check.

---

## How It Works

### Phase 1 — Cold Start
Uses a weighted heuristic on 3 basic features extracted from the webhook payload. Fast, no training needed, good baseline.

### Phase 2 — Background Learning
After each PR event, a background worker clones the repository, traverses all commits with PyDriller, applies the SZZ algorithm to label bug-inducing commits, and stores labeled feature samples.

### Phase 3 — Auto-Training
Once 50+ samples are accumulated for a tenant, XGBoost trains automatically. A SHAP explainer is fitted for interpretability. The model and explainer are saved to `./models/{tenant_id}/v{version}/` and tracked in MLflow.

### Phase 4 — Hot Start
Subsequent webhooks automatically use the ML model. Response time remains under 100ms.

---

## Features

| Feature | Description |
|---------|-------------|
| `churn` | Lines added + deleted |
| `files_changed_count` | Number of files modified |
| `entropy` | Change dispersion — higher = more scattered |
| `author_experience` | Author's commit count on touched files |
| `max_file_defect_density` | Historical bug rate in changed files |
| `max_service_error_rate` | Sentry error rate for affected services |

---

## Configuration

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

| Variable | Description | Default |
|----------|-------------|---------|
| `GITHUB_WEBHOOK_SECRET` | GitHub webhook signing secret | — |
| `DATABASE_URL` | SQLAlchemy async database URL | `sqlite+aiosqlite:///./prism.db` |
| `REDIS_URL` | Redis connection URL | `redis://localhost:6379` |
| `MLFLOW_TRACKING_URI` | MLflow tracking directory | `./mlruns` |
| `MODELS_DIR` | Model storage directory | `./models` |
| `MIN_SAMPLES_FOR_ML` | Samples needed before auto-training | `50` |
| `SENTRY_AUTH_TOKEN` | Sentry API token (optional) | — |

---

## Testing

```bash
# All 95 tests
pytest tests/ -v

# Unit tests only (no server required)
pytest tests/ --ignore=tests/test_e2e -v

# E2E tests (requires running server)
pytest tests/test_e2e/ -v

# With coverage
pytest tests/ --cov=prism --cov-report=html
```

---

## Project Structure

```
prism/
├── api/
│   ├── main.py                  # FastAPI app + lifespan
│   └── routers/
│       ├── webhook.py           # GitHub webhook handler
│       └── scores.py            # Score query endpoint
├── core/
│   ├── features/
│   │   └── feature_builder.py  # Feature extraction
│   ├── scorer/
│   │   ├── risk_scorer.py      # Unified scoring interface
│   │   └── heuristic.py        # Weighted heuristic fallback
│   ├── model/
│   │   ├── trainer.py          # XGBoost + SHAP training
│   │   └── registry.py         # Per-tenant model management
│   ├── ingestion/
│   │   ├── git_miner.py        # PyDriller wrapper
│   │   ├── szz_labeler.py      # Bug commit labeling
│   │   └── sentry_client.py    # Sentry API client
│   └── storage/
│       └── db.py               # SQLAlchemy async ORM
└── workers/
    └── mining_worker.py        # ARQ background worker

tests/                          # 95 tests (90 unit + 5 E2E)
demo_simple.py                  # Local demo (no server)
demo.py                         # Full API demo
demo.html                       # Interactive browser demo
```

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Web framework | FastAPI |
| Task queue | ARQ (Redis-backed) |
| Git mining | PyDriller |
| ML model | XGBoost |
| Explainability | SHAP |
| Experiment tracking | MLflow |
| ORM | SQLAlchemy (async) |
| Database | SQLite via aiosqlite |

---

## Performance

| Operation | Latency |
|-----------|---------|
| Webhook response (heuristic) | < 100ms |
| Webhook response (XGBoost) | < 100ms |
| Git mining job | 1–10 min |
| Model training | 1–5 sec |
| Model hot-reload | < 50ms |

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

1. Fork the repo
2. Create a feature branch: `git checkout -b feat/my-feature`
3. Add tests — maintain 95+ passing
4. Submit a Pull Request

---

## License

[MIT](LICENSE)
