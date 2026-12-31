"""Model definitions: three regressors behind one shared preprocessor."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

MODEL_NAMES = ("ridge", "random_forest", "hist_gradient_boosting")


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric features and one-hot encode categorical features.

    Unknown categories at prediction time are ignored rather than crashing,
    but validation still flags them before a prediction is made.
    """
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_model(name: str, seed: int = 42) -> Pipeline:
    """Build one unfitted pipeline by name."""
    if name == "ridge":
        estimator = Ridge(alpha=10.0)
    elif name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    elif name == "hist_gradient_boosting":
        estimator = HistGradientBoostingRegressor(
            learning_rate=0.06, max_iter=400, max_leaf_nodes=31, random_state=seed)
    else:
        raise ValueError(f"unknown model {name!r}; choose from {list(MODEL_NAMES)}")
    return Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", estimator)])


def build_all_models(seed: int = 42) -> dict[str, Pipeline]:
    """Build every candidate model, keyed by name, in a stable order."""
    return {name: build_model(name, seed=seed) for name in MODEL_NAMES}
