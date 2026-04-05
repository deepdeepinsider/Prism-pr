from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import shap
import xgboost as xgb

FEATURE_COLS = [
    "lines_added",
    "lines_deleted",
    "churn",
    "files_changed_count",
    "entropy",
    "author_experience",
    "max_file_defect_density",
    "mean_file_defect_density",
    "max_service_error_rate",
]


@dataclass
class Explanation:
    raw_score: float
    base_value: float
    top_factors: list[tuple[str, float]]
    shap_values: list[float]


class RistrettoModel:
    def __init__(self, booster: xgb.Booster, explainer: shap.TreeExplainer | None = None):
        self._booster = booster
        self._explainer = explainer

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        dmat = xgb.DMatrix(X, feature_names=FEATURE_COLS)
        return self._booster.predict(dmat)

    def explain(self, sample: dict[str, float]) -> Explanation:
        X = np.array([[sample.get(c, 0.0) for c in FEATURE_COLS]], dtype=np.float32)
        score = float(self.predict_proba(X)[0])

        if self._explainer is None:
            return Explanation(
                raw_score=score,
                base_value=0.5,
                top_factors=[],
                shap_values=[0.0] * len(FEATURE_COLS),
            )

        shap_vals = self._explainer.shap_values(X)
        if isinstance(shap_vals, list):
            shap_arr = shap_vals[0][0]
        else:
            shap_arr = shap_vals[0]

        base_value = float(self._explainer.expected_value)
        if isinstance(self._explainer.expected_value, (list, np.ndarray)):
            base_value = float(self._explainer.expected_value[0])

        pairs = sorted(
            zip(FEATURE_COLS, shap_arr.tolist()),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        return Explanation(
            raw_score=score,
            base_value=base_value,
            top_factors=pairs[:5],
            shap_values=shap_arr.tolist(),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._booster.save_model(str(path / "booster.json"))
        with open(path / "explainer.pkl", "wb") as f:
            pickle.dump(self._explainer, f)

    @classmethod
    def load(cls, path: str | Path) -> "RistrettoModel":
        path = Path(path)
        booster = xgb.Booster()
        booster.load_model(str(path / "booster.json"))
        explainer_path = path / "explainer.pkl"
        explainer = None
        if explainer_path.exists():
            with open(explainer_path, "rb") as f:
                explainer = pickle.load(f)
        return cls(booster, explainer)


class RistrettoTrainer:
    def __init__(self, n_estimators: int = 100, max_depth: int = 4):
        self._n_estimators = n_estimators
        self._max_depth = max_depth

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        tenant_id: str = "default",
        model_dir: str | None = None,
    ) -> RistrettoModel:
        pos = int(np.sum(y))
        neg = len(y) - pos
        scale_pos_weight = neg / pos if pos > 0 else 1.0

        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": self._max_depth,
            "scale_pos_weight": scale_pos_weight,
            "seed": 42,
        }

        dmat = xgb.DMatrix(X, label=y, feature_names=FEATURE_COLS)
        evals_result: dict = {}

        with mlflow.start_run(nested=True) as run:
            mlflow.log_params({
                "n_estimators": self._n_estimators,
                "max_depth": self._max_depth,
                "scale_pos_weight": round(scale_pos_weight, 4),
                "tenant_id": tenant_id,
            })

            booster = xgb.train(
                params,
                dmat,
                num_boost_round=self._n_estimators,
                evals=[(dmat, "train")],
                evals_result=evals_result,
                verbose_eval=False,
            )

            final_logloss = evals_result.get("train", {}).get("logloss", [None])[-1]
            if final_logloss is not None:
                mlflow.log_metric("train_logloss", final_logloss)

            try:
                explainer = shap.TreeExplainer(booster)
            except Exception:
                explainer = None

            model = RistrettoModel(booster, explainer)

            if model_dir is not None:
                save_path = Path(model_dir)
                model.save(save_path)
                mlflow.log_artifacts(str(save_path), artifact_path="model")
                mlflow.register_model(f"runs:/{run.info.run_id}/model", f"ristretto-{tenant_id}")

        return model
