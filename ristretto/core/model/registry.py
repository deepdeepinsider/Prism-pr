from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
            self._samples[tenant_id] = []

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
