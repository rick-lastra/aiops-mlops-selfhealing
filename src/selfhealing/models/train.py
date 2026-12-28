"""Baselines, candidate models and the selection protocol."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from selfhealing.data.contracts import FEATURES, TARGET, assert_no_leakage
from selfhealing.models.features import LAG_FEATURES

CATEGORICAL = ("season", "mnth", "hr", "weekday", "weathersit")


def build_candidates(config: dict) -> dict[str, tuple[Pipeline, tuple[str, ...]]]:
    """Return {name: (unfitted pipeline, feature names)}."""
    candidates = {}
    for suffix, features in (("", FEATURES), ("_lags", LAG_FEATURES)):
        assert_no_leakage(features)
        numeric = [name for name in features if name not in CATEGORICAL]
        encoder = ColumnTransformer(
            [
                ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL)),
                (
                    "numeric",
                    Pipeline(
                        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                    ),
                    numeric,
                ),
            ]
        )
        linear = Pipeline([("prepare", encoder), ("model", Ridge(**config["ridge"]))])
        boosting = Pipeline(
            [
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="poisson",
                        early_stopping=False,
                        random_state=config["seed"],
                        **config["gradient_boosting"],
                    ),
                )
            ]
        )
        candidates[f"ridge{suffix}"] = (linear, features)
        candidates[f"boosting{suffix}"] = (boosting, features)
    return candidates


def inputs(frame: pd.DataFrame, features) -> pd.DataFrame:
    return frame[list(features)].astype("float64")


def score(actual, predicted) -> dict[str, float]:
    predicted = np.clip(predicted, 0, None)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
    }


def baseline_predictions(fit: pd.DataFrame, evaluate: pd.DataFrame) -> dict[str, np.ndarray]:
    """Historical hourly profile, and the demand seen one week earlier."""
    profile = fit.groupby(["workingday", "hr"])[TARGET].mean()
    keys = pd.MultiIndex.from_frame(evaluate[["workingday", "hr"]])
    by_profile = profile.reindex(keys).fillna(fit[TARGET].mean()).to_numpy()
    last_week = evaluate["lag_168h"].to_numpy(dtype=float)
    return {
        "baseline_profile": by_profile,
        "baseline_last_week": np.where(np.isnan(last_week), by_profile, last_week),
    }


def select_and_evaluate(blocks: dict[str, pd.DataFrame], config: dict) -> dict:
    """Choose on valid, refit on train + valid, then score test exactly once."""
    train, valid, test = blocks["train"], blocks["valid"], blocks["test"]
    comparison = []
    for name, predicted in baseline_predictions(train, valid).items():
        comparison.append({"name": name, "valid": score(valid[TARGET], predicted)})

    candidates = build_candidates(config)
    for name, (model, features) in candidates.items():
        model.fit(inputs(train, features), train[TARGET])
        comparison.append(
            {
                "name": name,
                "train": score(train[TARGET], model.predict(inputs(train, features))),
                "valid": score(valid[TARGET], model.predict(inputs(valid, features))),
            }
        )

    models_only = [row for row in comparison if row["name"] in candidates]
    champion = min(models_only, key=lambda row: row["valid"]["mae"])["name"]

    history = pd.concat([train, valid])
    model, features = candidates[champion]
    model.fit(inputs(history, features), history[TARGET])
    champion_test = score(test[TARGET], model.predict(inputs(test, features)))
    baselines_test = {
        name: score(test[TARGET], predicted)
        for name, predicted in baseline_predictions(history, test).items()
    }
    best_baseline = min(value["mae"] for value in baselines_test.values())
    return {
        "champion": champion,
        "features": list(features),
        "model": model,
        "example": inputs(test, features).head(3),
        "comparison": comparison,
        "test": {"champion": champion_test, **baselines_test},
        "passes_gate": champion_test["mae"] < best_baseline,
    }
