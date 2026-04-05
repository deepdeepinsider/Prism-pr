import pytest
import numpy as np
from ristretto.core.model.registry import ModelRegistry, ModelMeta
from ristretto.core.model.trainer import FEATURE_COLS


def make_features(seed=0):
    rng = np.random.default_rng(seed)
    return {col: float(rng.random()) for col in FEATURE_COLS}


def test_none_for_new_tenant():
    registry = ModelRegistry()
    assert registry.get_model("tenant_new") is None


def test_auto_train_at_50_samples():
    registry = ModelRegistry(min_samples=50)
    for i in range(49):
        registry.add_sample("t1", make_features(i), i % 2)
    assert registry.get_model("t1") is None

    registry.add_sample("t1", make_features(99), 1)
    assert registry.get_model("t1") is not None


def test_auto_train_at_custom_threshold():
    registry = ModelRegistry(min_samples=10)
    for i in range(10):
        registry.add_sample("t2", make_features(i), i % 2)
    assert registry.get_model("t2") is not None


def test_retrain_on_drift():
    registry = ModelRegistry()
    meta = ModelMeta(tenant_id="t3", accuracy=0.85, version=1)
    from ristretto.core.model.trainer import RistrettoTrainer
    X = np.random.rand(60, len(FEATURE_COLS)).astype(np.float32)
    y = (np.random.rand(60) > 0.7).astype(np.float32)
    model = RistrettoTrainer().fit(X, y)
    registry.register(model, meta)
    assert registry.needs_retrain("t3", recent_accuracy=0.70) is True


def test_no_retrain_if_stable():
    registry = ModelRegistry()
    meta = ModelMeta(tenant_id="t4", accuracy=0.85, version=1)
    from ristretto.core.model.trainer import RistrettoTrainer
    X = np.random.rand(60, len(FEATURE_COLS)).astype(np.float32)
    y = (np.random.rand(60) > 0.7).astype(np.float32)
    model = RistrettoTrainer().fit(X, y)
    registry.register(model, meta)
    assert registry.needs_retrain("t4", recent_accuracy=0.84) is False


def test_register_and_get():
    registry = ModelRegistry()
    from ristretto.core.model.trainer import RistrettoTrainer
    X = np.random.rand(60, len(FEATURE_COLS)).astype(np.float32)
    y = (np.random.rand(60) > 0.7).astype(np.float32)
    model = RistrettoTrainer().fit(X, y)
    meta = ModelMeta(tenant_id="t5", version=1)
    registry.register(model, meta)
    assert registry.get_model("t5") is model


def test_needs_retrain_unknown_tenant():
    registry = ModelRegistry()
    assert registry.needs_retrain("unknown", 0.5) is False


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
