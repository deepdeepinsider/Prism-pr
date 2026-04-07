import pytest
from ristretto.core.scorer.risk_scorer import RiskScorer, RiskLevel, RiskResult
from ristretto.core.model.trainer import RistrettoTrainer, FEATURE_COLS
import numpy as np


def make_model():
    X = np.random.rand(60, len(FEATURE_COLS)).astype(np.float32)
    y = (np.random.rand(60) > 0.7).astype(np.float32)
    return RistrettoTrainer().fit(X, y)


def test_cold_high_churn_is_high():
    scorer = RiskScorer()
    features = {
        "churn": 1000,
        "files_changed_count": 20,
        "entropy": 3.0,
        "author_experience": 0,
        "max_file_defect_density": 1.0,
        "max_service_error_rate": 0.5,
    }
    result = scorer.score(features)
    assert result.level == RiskLevel.HIGH


def test_cold_small_change_is_low():
    scorer = RiskScorer()
    features = {
        "churn": 5,
        "files_changed_count": 1,
        "entropy": 0.0,
        "author_experience": 100,
        "max_file_defect_density": 0.0,
        "max_service_error_rate": 0.0,
    }
    result = scorer.score(features)
    assert result.level == RiskLevel.LOW


def test_sentry_spike_elevates_score():
    scorer = RiskScorer()
    low_error = scorer.score({"max_service_error_rate": 0.0, "churn": 10})
    high_error = scorer.score({"max_service_error_rate": 1.0, "churn": 10})
    assert high_error.score > low_error.score


def test_score_always_in_range():
    scorer = RiskScorer()
    for _ in range(20):
        features = {
            "churn": float(np.random.randint(0, 2000)),
            "files_changed_count": float(np.random.randint(0, 50)),
            "entropy": float(np.random.uniform(0, 5)),
            "author_experience": float(np.random.randint(0, 200)),
            "max_file_defect_density": float(np.random.uniform(0, 2)),
            "max_service_error_rate": float(np.random.uniform(0, 1)),
        }
        result = scorer.score(features)
        assert 0.0 <= result.score <= 1.0


def test_model_used_heuristic():
    scorer = RiskScorer()
    result = scorer.score({})
    assert result.model_used == "heuristic"


def test_model_used_xgboost():
    model = make_model()
    scorer = RiskScorer(model=model)
    result = scorer.score({col: 0.5 for col in FEATURE_COLS})
    assert result.model_used == "xgboost"


def test_includes_top_factors():
    scorer = RiskScorer()
    result = scorer.score({"churn": 500, "files_changed_count": 10})
    assert isinstance(result.top_factors, list)
    assert len(result.top_factors) > 0


def test_risk_level_enum_values():
    assert RiskLevel.LOW == "LOW"
    assert RiskLevel.MEDIUM == "MEDIUM"
    assert RiskLevel.HIGH == "HIGH"
