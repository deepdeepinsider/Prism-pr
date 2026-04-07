import pytest
from ristretto.core.features.feature_builder import extract


def test_churn_extraction():
    features = extract({"lines_added": 100, "lines_deleted": 50})
    assert features["churn"] == 150
    assert features["lines_added"] == 100
    assert features["lines_deleted"] == 50


def test_churn_from_fields():
    features = extract({"churn": 200})
    assert features["churn"] == 200


def test_files_changed_count():
    features = extract({"files_changed_count": 7})
    assert features["files_changed_count"] == 7


def test_file_entropy_from_files():
    features = extract({"files": ["a.py", "b.py", "c.py", "d.py"]})
    assert features["entropy"] > 0


def test_entropy_concentrated():
    features = extract({"files": ["a.py"] * 10})
    assert features["entropy"] == pytest.approx(0.0)


def test_hotspot_score_from_history():
    history = {
        "src/hot.py": {"defect_count": 5, "commit_count": 10},
        "src/cold.py": {"defect_count": 0, "commit_count": 10},
    }
    features = extract(
        {"files": ["src/hot.py", "src/cold.py"]},
        history=history,
    )
    assert features["max_file_defect_density"] == pytest.approx(0.5)
    assert features["mean_file_defect_density"] == pytest.approx(0.25)


def test_production_error_signal():
    features = extract({"sentry_signals": [0.1, 0.3, 0.05]})
    assert features["max_service_error_rate"] == pytest.approx(0.3)


def test_missing_signals_default_to_zero():
    features = extract({})
    assert features["churn"] == 0
    assert features["entropy"] == 0
    assert features["author_experience"] == 0
    assert features["max_file_defect_density"] == 0
    assert features["max_service_error_rate"] == 0


def test_author_experience_passed_through():
    features = extract({"author_experience": 42})
    assert features["author_experience"] == 42
