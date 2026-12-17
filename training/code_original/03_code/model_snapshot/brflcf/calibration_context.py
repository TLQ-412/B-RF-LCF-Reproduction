"""Calibration routines used for the survey benchmarks."""
from __future__ import annotations
from typing import Any
import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from brflcf.experiment import valid_grouped_splits
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss
def _logit_feature(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def _fit_monotone_calibrator(
    logit_score: np.ndarray, observed: np.ndarray, c_value: float
) -> tuple[float, float, bool]:
    """Fit logistic recalibration while preventing reversal of score ordering."""

    x = np.asarray(logit_score, dtype=float).reshape(-1)
    y = np.asarray(observed, dtype=float)
    prevalence = float(np.clip(y.mean(), 1e-7, 1 - 1e-7))
    initial = np.array([math.log(prevalence / (1 - prevalence)), 1.0])

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        intercept, slope = parameters
        linear = intercept + slope * x
        # Penalize only the slope, matching the usual unpenalized intercept.
        loss = np.logaddexp(0.0, linear).sum() - np.dot(y, linear)
        loss += 0.5 * slope * slope / float(c_value)
        residual = expit(linear) - y
        gradient = np.array(
            [residual.sum(), np.dot(residual, x) + slope / float(c_value)]
        )
        return float(loss), gradient

    fitted = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None), (0.0, None)],
        options={"maxiter": 2000},
    )
    if not fitted.success:
        raise RuntimeError(f"Monotone calibration failed: {fitted.message}")
    intercept, slope = fitted.x
    return float(intercept), float(slope), bool(slope <= 1e-8)


def spatial_cross_fitted_calibration(
    observed: np.ndarray,
    raw_score: np.ndarray,
    groups: np.ndarray,
    requested_folds: int,
    seed: int,
    c_value: float,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, float]]:
    """Fit logit-score Platt calibration without evaluating on calibration labels."""

    observed = np.asarray(observed, dtype=int)
    raw_score = np.asarray(raw_score, dtype=float)
    X = _logit_feature(raw_score)
    splits = valid_grouped_splits(X, observed, groups, requested_folds, seed)
    calibrated = np.full(len(observed), np.nan, dtype=float)
    fold_ids = np.full(len(observed), -1, dtype=int)
    coefficient_rows = []
    for fold, (fit_idx, test_idx) in enumerate(splits):
        intercept, slope, at_bound = _fit_monotone_calibrator(
            X[fit_idx], observed[fit_idx], c_value
        )
        calibrated[test_idx] = expit(intercept + slope * X[test_idx, 0])
        fold_ids[test_idx] = fold
        coefficient_rows.append(
            {
                "Calibration_Fold": fold,
                "N_Calibration": int(len(fit_idx)),
                "N_Evaluation": int(len(test_idx)),
                "N_Presence_Calibration": int(observed[fit_idx].sum()),
                "N_Presence_Evaluation": int(observed[test_idx].sum()),
                "Intercept": intercept,
                "Slope": slope,
                "Slope_At_Lower_Bound": at_bound,
            }
        )
    if np.isnan(calibrated).any() or np.any(fold_ids < 0):
        raise RuntimeError("Cross-fitted calibration did not predict every PA site")
    final_intercept, final_slope, final_at_bound = _fit_monotone_calibrator(
        X, observed, c_value
    )
    final_parameters = {
        "Intercept": final_intercept,
        "Slope": final_slope,
        "Slope_At_Lower_Bound": final_at_bound,
        "N": int(len(observed)),
        "N_Presence": int(observed.sum()),
        "Use": "deployment mapping only; not used for reported cross-fitted metrics",
    }
    return calibrated, fold_ids, pd.DataFrame(coefficient_rows), final_parameters


def spatial_cross_fitted_prevalence(
    observed: np.ndarray,
    groups: np.ndarray,
    requested_folds: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """A no-covariate reference using only training-fold PA prevalence."""

    observed = np.asarray(observed, dtype=int)
    dummy = np.zeros((len(observed), 1), dtype=float)
    splits = valid_grouped_splits(dummy, observed, groups, requested_folds, seed)
    probability = np.full(len(observed), np.nan, dtype=float)
    fold_ids = np.full(len(observed), -1, dtype=int)
    rows = []
    for fold, (fit_idx, test_idx) in enumerate(splits):
        # Jeffreys smoothing prevents exact zero/one probabilities for sparse taxa.
        value = (float(observed[fit_idx].sum()) + 0.5) / (len(fit_idx) + 1.0)
        probability[test_idx] = value
        fold_ids[test_idx] = fold
        rows.append(
            {
                "Calibration_Fold": fold,
                "N_Calibration": int(len(fit_idx)),
                "N_Evaluation": int(len(test_idx)),
                "N_Presence_Calibration": int(observed[fit_idx].sum()),
                "N_Presence_Evaluation": int(observed[test_idx].sum()),
                "Training_Fold_Prevalence_Smoothed": value,
            }
        )
    if np.isnan(probability).any() or np.any(fold_ids < 0):
        raise RuntimeError("Cross-fitted prevalence baseline did not predict every PA site")
    return probability, fold_ids, pd.DataFrame(rows)


def equal_count_calibration_curve(
    observed: np.ndarray, probability: np.ndarray, bins: int = 10
) -> tuple[float, pd.DataFrame]:
    observed = np.asarray(observed, dtype=int)
    probability = np.asarray(probability, dtype=float)
    order = np.argsort(probability, kind="mergesort")
    records = []
    ece = 0.0
    for index, selected in enumerate(np.array_split(order, min(bins, len(order)))):
        if len(selected) == 0:
            continue
        predicted = float(probability[selected].mean())
        empirical = float(observed[selected].mean())
        weight = len(selected) / len(order)
        gap = abs(predicted - empirical)
        ece += weight * gap
        records.append(
            {
                "Bin": index + 1,
                "N": int(len(selected)),
                "Mean_Predicted": predicted,
                "Observed_Rate": empirical,
                "Absolute_Gap": gap,
            }
        )
    return float(ece), pd.DataFrame(records)


def probability_metrics(
    species: str,
    model: str,
    calibration: str,
    observed: np.ndarray,
    probability: np.ndarray,
) -> tuple[dict[str, Any], pd.DataFrame]:
    probability = np.clip(np.asarray(probability, dtype=float), 1e-7, 1 - 1e-7)
    observed = np.asarray(observed, dtype=int)
    ece, curve = equal_count_calibration_curve(observed, probability)
    row = {
        "Species": species,
        "Model": model,
        "Calibration": calibration,
        "N": int(len(observed)),
        "N_Presence": int(observed.sum()),
        "Prevalence": float(observed.mean()),
        "Mean_Predicted": float(probability.mean()),
        "Calibration_In_The_Large_Error": float(probability.mean() - observed.mean()),
        "Brier_Score": float(brier_score_loss(observed, probability)),
        "Log_Loss": float(log_loss(observed, probability, labels=[0, 1])),
        "ECE": ece,
        "PR_AUC": float(average_precision_score(observed, probability)),
        "ROC_AUC": float(roc_auc_score(observed, probability)),
    }
    curve.insert(0, "Calibration", calibration)
    curve.insert(0, "Model", model)
    curve.insert(0, "Species", species)
    return row, curve
