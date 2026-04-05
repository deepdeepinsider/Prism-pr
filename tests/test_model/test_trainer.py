import pytest
import numpy as np
from ristretto.core.model.trainer import RistrettoTrainer, RistrettoModel, FEATURE_COLS


def make_training_data(n=60, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.random((n, len(FEATURE_COLS))).astype(np.float32)
    y = (rng.random(n) > 0.7).astype(np.float32)
    return X, y


def test_train_on_50_samples():
    X, y = make_training_data(50)
    trainer = RistrettoTrainer()
    model = trainer.fit(X, y)
    assert model is not None


def test_predict_proba_in_range():
    X, y = make_training_data(60)
    trainer = RistrettoTrainer()
    model = trainer.fit(X, y)
    preds = model.predict_proba(X)
    assert np.all(preds >= 0.0)
    assert np.all(preds <= 1.0)


def test_handle_class_imbalance():
    rng = np.random.default_rng(0)
    X = rng.random((80, len(FEATURE_COLS))).astype(np.float32)
    # Heavily imbalanced: 5% positive
    y = (rng.random(80) > 0.95).astype(np.float32)
    trainer = RistrettoTrainer()
    model = trainer.fit(X, y)
    preds = model.predict_proba(X)
    assert preds.shape[0] == 80


def test_shap_explanation(tmp_path):
    X, y = make_training_data(60)
    trainer = RistrettoTrainer()
    model = trainer.fit(X, y)
    sample = {col: float(X[0, i]) for i, col in enumerate(FEATURE_COLS)}
    explanation = model.explain(sample)
    assert 0.0 <= explanation.raw_score <= 1.0
    assert len(explanation.shap_values) == len(FEATURE_COLS)


def test_persist_and_load(tmp_path):
    X, y = make_training_data(60)
    trainer = RistrettoTrainer()
    model = trainer.fit(X, y)
    model.save(tmp_path / "model")
    loaded = RistrettoModel.load(tmp_path / "model")
    orig_preds = model.predict_proba(X)
    loaded_preds = loaded.predict_proba(X)
    np.testing.assert_allclose(orig_preds, loaded_preds, rtol=1e-5)


def test_top_factors_present():
    X, y = make_training_data(60)
    trainer = RistrettoTrainer()
    model = trainer.fit(X, y)
    sample = {col: float(X[0, i]) for i, col in enumerate(FEATURE_COLS)}
    explanation = model.explain(sample)
    assert isinstance(explanation.top_factors, list)
    assert len(explanation.top_factors) <= 5


from unittest.mock import patch, MagicMock


def test_mlflow_logs_params_and_metrics():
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
        trainer.fit(X, y, tenant_id="tenant_mlflow", model_dir=str(tmp_path / "model"))

        mock_mlflow.register_model.assert_called_once()
