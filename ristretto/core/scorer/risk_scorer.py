from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from ristretto.core.scorer.heuristic import heuristic_score
from ristretto.core.model.trainer import FEATURE_COLS


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@dataclass
class RiskResult:
    score: float
    level: RiskLevel
    top_factors: list[tuple[str, float]]
    model_used: str


def _level_from_score(score: float) -> RiskLevel:
    if score >= 0.7:
        return RiskLevel.HIGH
    if score >= 0.4:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


class RiskScorer:
    def __init__(self, model=None):
        self._model = model

    def score(self, features: dict[str, float]) -> RiskResult:
        if self._model is not None:
            X = np.array(
                [[features.get(c, 0.0) for c in FEATURE_COLS]], dtype=np.float32
            )
            proba = self._model.predict_proba(X)
            raw_score = float(proba[0])
            raw_score = max(0.0, min(1.0, raw_score))

            try:
                explanation = self._model.explain(features)
                top_factors = explanation.top_factors
            except Exception:
                top_factors = []

            return RiskResult(
                score=raw_score,
                level=_level_from_score(raw_score),
                top_factors=top_factors,
                model_used="xgboost",
            )

        raw_score, contributions = heuristic_score(features)
        raw_score = max(0.0, min(1.0, raw_score))
        return RiskResult(
            score=raw_score,
            level=_level_from_score(raw_score),
            top_factors=contributions[:5],
            model_used="heuristic",
        )
