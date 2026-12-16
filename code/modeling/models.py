"""
Serializable, Config-Driven Classification Models for Power Outage Severity.

Purpose:
    Define simple baselines, calibrated L2 Logistic Regression, Random Forest,
    and shallow regularized XGBoost wrappers with clean tabular preprocessing
    and joblib serialization.

Why this design:
    1. Resist over-modeling on ~2,440 incidents: Every model family is
       deliberately constrained (smoothed empirical rules, L2 Logistic
       Regression, bagged RF, or depth-3 regularized GBDT) and governed by
       hyperparameters in `config.yaml`.
    2. Prevent train-to-validation/test preprocessing leakage: `TabularDesignMatrix`
       fits numeric z-score means/stds and one-hot column schemas strictly on
       the training split inside each CV fold and aligns unseen categories cleanly.
    3. Honest probability calibration: `PlattCalibrator` fits sigmoid rescaling
       strictly on 2020-2024 out-of-fold probabilities rather than in-sample
       training predictions or the held-out 2025 test set.
    4. Environment resilience: Uses pure NumPy IRLS (exact convex Newton-Raphson)
       for L2 Logistic Regression and native `xgboost.train` (`Booster`) for both
       Random Forest (`num_parallel_tree`, `num_boost_round=1`) and shallow GBDT,
       avoiding blocked scikit-learn Cython extensions under Windows Application Control.
"""

from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb


_WRAPPER_ONLY_KEYS = {"num_boost_round", "platt_c"}


def extract_xgb_params(section_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build native `xgb.train` params from YAML while dropping wrapper-only keys."""
    # Keeps YAML as single source of truth so new booster options work without code edits
    params = {k: v for k, v in section_cfg.items() if k not in _WRAPPER_ONLY_KEYS}
    params.setdefault("nthread", 1)
    return params


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _fit_l2_logistic_irls(
    X: np.ndarray,
    y: np.ndarray,
    c_reg: float,
    max_iter: int = 30,
    tol: float = 1e-8,
) -> tuple[float, np.ndarray]:
    """Fit exact L2-regularized Logistic Regression via Newton-Raphson IRLS."""
    lam = 1.0 / float(c_reg)
    n_samples, n_features = X.shape
    X_aug = np.column_stack([np.ones(n_samples, dtype=float), X])
    weights = np.zeros(n_features + 1, dtype=float)
    # Do not penalize the intercept (index 0)
    reg_diag = np.diag([0.0] + [lam] * n_features)
    y_vec = np.asarray(y, dtype=float)

    # Newton-Raphson iterations minimizing regularized negative log-likelihood
    for _ in range(max_iter):
        logits = X_aug @ weights
        probs = _sigmoid(logits)
        # Fisher weights plus small jitter prevent zero-variance degeneracy
        diag_w = probs * (1.0 - probs) + 1e-12
        grad = X_aug.T @ (probs - y_vec) + reg_diag @ weights
        hessian = (X_aug.T * diag_w) @ X_aug + reg_diag
        # Small ridge floor on intercept guarantees invertibility on tiny folds
        hessian[0, 0] += 1e-8
        step = np.linalg.solve(hessian, grad)
        weights -= step
        if float(np.max(np.abs(step))) < tol:
            break
    return float(weights[0]), weights[1:].copy()


class TabularDesignMatrix:
    """Fit-transform numeric standardization + one-hot encoding without leakage."""

    def __init__(self, numeric_cols: list[str], categorical_cols: list[str]) -> None:
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.num_means_: pd.Series | None = None
        self.num_stds_: pd.Series | None = None
        self.cat_columns_: list[str] = []
        self.feature_names_: list[str] = []

    def fit(self, df: pd.DataFrame) -> "TabularDesignMatrix":
        """Learn scaling statistics and category levels strictly on training data."""
        # Fit z-score statistics and dummy vocabulary on training rows only to avoid val/test leakage
        if self.numeric_cols:
            self.num_means_ = df[self.numeric_cols].mean()
            self.num_stds_ = df[self.numeric_cols].std(ddof=0).replace(0.0, 1.0)
        if self.categorical_cols:
            dummies = pd.get_dummies(df[self.categorical_cols].astype(str), drop_first=False, dtype=float)
            self.cat_columns_ = list(dummies.columns)
        else:
            self.cat_columns_ = []
        self.feature_names_ = list(self.numeric_cols) + list(self.cat_columns_)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform a feature DataFrame using fitted training statistics and schema."""
        if self.numeric_cols:
            assert self.num_means_ is not None and self.num_stds_ is not None
            X_num = ((df[self.numeric_cols] - self.num_means_) / self.num_stds_).to_numpy(dtype=float)
        else:
            X_num = np.empty((len(df), 0), dtype=float)

        # Zero-fill any category levels absent in eval data so XGBoost DMatrix column order stays exact
        if self.categorical_cols:
            dummies = pd.get_dummies(df[self.categorical_cols].astype(str), drop_first=False, dtype=float)
            dummies = dummies.reindex(columns=self.cat_columns_, fill_value=0.0)
            X_cat = dummies.to_numpy(dtype=float)
        else:
            X_cat = np.empty((len(df), 0), dtype=float)
        return np.hstack([X_num, X_cat])

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit on `df` and return its transformed design matrix."""
        return self.fit(df).transform(df)


class PlattCalibrator:
    """Logistic (Platt) probability calibration fit on out-of-fold log-odds."""

    def __init__(self, c_reg: float = 10.0) -> None:
        self.c_reg = float(c_reg)
        self.intercept_: float = 0.0
        self.slope_: float = 1.0

    @staticmethod
    def _to_logits(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        """Fit 1D sigmoid calibration parameters on out-of-fold probabilities."""
        X_logit = self._to_logits(raw_probs)
        b, coef = _fit_l2_logistic_irls(X_logit, y_true, c_reg=self.c_reg)
        self.intercept_ = float(b)
        self.slope_ = float(coef[0])
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        """Apply calibrated sigmoid mapping to raw model probabilities."""
        X_logit = self._to_logits(raw_probs)
        return _sigmoid(self.intercept_ + self.slope_ * X_logit[:, 0])


class PrevalenceBaselineModel:
    """Trivial baseline predicting constant training Major incident prevalence."""

    model_name = "baseline_prevalence"

    def __init__(self) -> None:
        self.prior_rate_: float = 0.0

    def fit(self, df_train: pd.DataFrame, y_train: np.ndarray) -> "PrevalenceBaselineModel":
        self.prior_rate_ = float(np.mean(y_train))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.prior_rate_, dtype=float)


class EventTypeRuleBaselineModel:
    """One-feature baseline using Laplace-smoothed Major rates per primary_event_type."""

    model_name = "baseline_event_type_rule"

    def __init__(self, alpha: float = 5.0) -> None:
        self.alpha = float(alpha)
        self.global_prior_: float = 0.0
        self.rate_map_: dict[str, float] = {}

    def fit(self, df_train: pd.DataFrame, y_train: np.ndarray) -> "EventTypeRuleBaselineModel":
        y_arr = np.asarray(y_train, dtype=float)
        self.global_prior_ = float(np.mean(y_arr))
        tmp = pd.DataFrame({
            "primary_event_type": df_train["primary_event_type"].astype(str).values,
            "y": y_arr,
        })
        # Laplace-smoothed positive rate shrinks tiny event-type counts toward the global base rate
        grouped = tmp.groupby("primary_event_type")["y"].agg(["sum", "count"])
        self.rate_map_ = {
            str(evt): float((row["sum"] + self.alpha * self.global_prior_) / (row["count"] + self.alpha))
            for evt, row in grouped.iterrows()
        }
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return (
            df["primary_event_type"]
            .astype(str)
            .map(lambda k: self.rate_map_.get(k, self.global_prior_))
            .to_numpy(dtype=float)
        )


class LogisticRegressionL2Model:
    """Interpretable L2-regularized Logistic Regression with optional Platt calibration."""

    model_name = "logistic_regression"

    def __init__(
        self,
        numeric_cols: list[str],
        categorical_cols: list[str],
        c_reg: float = 0.5,
        max_iter: int = 30,
        tol: float = 1e-8,
        platt_c: float = 10.0,
    ) -> None:
        self.preprocessor = TabularDesignMatrix(numeric_cols, categorical_cols)
        self.c_reg = float(c_reg)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.platt_c = float(platt_c)
        self.intercept_: float = 0.0
        self.coef_: np.ndarray = np.array([], dtype=float)
        self.calibrator_: PlattCalibrator | None = None

    def fit(self, df_train: pd.DataFrame, y_train: np.ndarray) -> "LogisticRegressionL2Model":
        X_tr = self.preprocessor.fit_transform(df_train)
        self.intercept_, self.coef_ = _fit_l2_logistic_irls(
            X_tr, y_train, c_reg=self.c_reg, max_iter=self.max_iter, tol=self.tol
        )
        return self

    def predict_raw_proba(self, df: pd.DataFrame) -> np.ndarray:
        X_eval = self.preprocessor.transform(df)
        return _sigmoid(self.intercept_ + X_eval @ self.coef_)

    def fit_calibrator(self, oof_raw_probs: np.ndarray, y_oof: np.ndarray) -> None:
        """Fit Platt calibrator strictly on out-of-fold predictions."""
        self.calibrator_ = PlattCalibrator(c_reg=self.platt_c).fit(oof_raw_probs, y_oof)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw_p = self.predict_raw_proba(df)
        if self.calibrator_ is not None:
            return self.calibrator_.transform(raw_p)
        return raw_p

    def get_feature_effects(self) -> pd.DataFrame:
        """Return standardized log-odds coefficients and odds ratios."""
        rows = [
            {
                "feature": name,
                "coefficient_log_odds": round(float(w), 4),
                "abs_importance": round(abs(float(w)), 4),
                "odds_ratio": round(float(np.exp(np.clip(w, -10.0, 10.0))), 4),
            }
            for name, w in zip(self.preprocessor.feature_names_, self.coef_)
        ]
        return pd.DataFrame(rows).sort_values("abs_importance", ascending=False).reset_index(drop=True)


class XGBoostNativeModel:
    """Native XGBoost wrapper supporting both Random Forest bagging and Shallow GBDT."""

    def __init__(
        self,
        model_name: str,
        numeric_cols: list[str],
        categorical_cols: list[str],
        xgb_params: dict[str, Any],
        num_boost_round: int,
        seed: int = 42,
        platt_c: float = 10.0,
    ) -> None:
        self.model_name = model_name
        self.preprocessor = TabularDesignMatrix(numeric_cols, categorical_cols)
        self.xgb_params = dict(xgb_params)
        self.xgb_params["seed"] = int(seed)
        self.xgb_params["verbosity"] = 0
        self.num_boost_round = int(num_boost_round)
        self.platt_c = float(platt_c)
        self.booster_: xgb.Booster | None = None
        self.calibrator_: PlattCalibrator | None = None

    def fit(self, df_train: pd.DataFrame, y_train: np.ndarray) -> "XGBoostNativeModel":
        # Convert fitted tabular features to native XGBoost DMatrix and train trees with YAML params
        X_tr = self.preprocessor.fit_transform(df_train)
        dtrain = xgb.DMatrix(X_tr, label=np.asarray(y_train, dtype=float), feature_names=self.preprocessor.feature_names_)
        self.booster_ = xgb.train(self.xgb_params, dtrain, num_boost_round=self.num_boost_round)
        return self

    def predict_raw_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.booster_ is not None
        X_eval = self.preprocessor.transform(df)
        deval = xgb.DMatrix(X_eval, feature_names=self.preprocessor.feature_names_)
        return np.asarray(self.booster_.predict(deval), dtype=float)

    def fit_calibrator(self, oof_raw_probs: np.ndarray, y_oof: np.ndarray) -> None:
        """Fit Platt calibrator strictly on out-of-fold predictions."""
        self.calibrator_ = PlattCalibrator(c_reg=self.platt_c).fit(oof_raw_probs, y_oof)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw_p = self.predict_raw_proba(df)
        if self.calibrator_ is not None:
            return self.calibrator_.transform(raw_p)
        return raw_p

    def get_feature_importances(self) -> pd.DataFrame:
        """Return total split gain importance per encoded feature."""
        assert self.booster_ is not None
        gains = self.booster_.get_score(importance_type="total_gain")
        total = sum(gains.values()) or 1.0
        rows = [
            {
                "feature": name,
                "total_gain": round(float(gains.get(name, 0.0)), 4),
                "normalized_importance": round(float(gains.get(name, 0.0) / total), 4),
            }
            for name in self.preprocessor.feature_names_
        ]
        return pd.DataFrame(rows).sort_values("normalized_importance", ascending=False).reset_index(drop=True)
