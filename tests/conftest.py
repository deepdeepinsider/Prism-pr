import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from ristretto.api.main import app


@pytest.fixture
def pr_payload():
    return {
        "action": "opened",
        "pull_request": {
            "number": 42,
            "additions": 500,
            "deletions": 100,
            "changed_files": 15,
        },
        "repository": {"full_name": "org/repo"},
    }


@pytest.fixture
def push_payload():
    return {"ref": "refs/heads/main", "commits": []}
