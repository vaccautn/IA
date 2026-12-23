"""Deterministic validation-only threshold calibration for CORAL BCS logits."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from .constants import NUM_CLASSES, NUM_THRESHOLDS
from .metrics import derive_category_metrics
from .model import DEFAULT_DECISION_THRESHOLDS, predict

CALIBRATION_GRID_MIN = 0.15
CALIBRATION_GRID_MAX = 0.85
CALIBRATION_GRID_STEP = 0.02
CALIBRATION_PASSES = 3
_TIE_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class ThresholdCalibrationResult:
    """Summary of coordinate-ascent threshold calibration on validation logits."""

    thresholds: tuple[float, ...]
    improved: bool
    uncalibrated_objective: float
    calibrated_objective: float
    uncalibrated_metrics: dict[str, Any]
    calibrated_metrics: dict[str, Any]


def gate_aligned_objective(
    metrics: Mapping[str, Any],
    *,
    error_ge_2_limit: float = 0.05,
) -> float:
    """Score validation metrics toward balanced Macro-F1, MAE, and low >=2 errors."""
    max_err2 = max(
        (value for value in metrics["error_ge_2_by_class"].values() if value is not None),
        default=0.0,
    )
    penalty = 2.0 * max(0.0, float(max_err2) - float(error_ge_2_limit))
    return (
        float(metrics["macro_f1"])
        + 0.5 * float(metrics["balanced_accuracy"])
        - 0.25 * float(metrics["ordinal_mae"])
        - penalty
    )


def _confusion_from_indices(y_true: Tensor, y_pred: Tensor) -> list[list[int]]:
    flat = y_true * NUM_CLASSES + y_pred
    counts = torch.bincount(flat, minlength=NUM_CLASSES * NUM_CLASSES)
    return counts.reshape(NUM_CLASSES, NUM_CLASSES).tolist()


def metrics_from_logits(
    logits: Tensor,
    levels: Tensor,
    thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Derive canonical BCS category metrics directly from logits and thresholds."""
    if logits.ndim != 2 or logits.shape[1] != NUM_THRESHOLDS:
        raise ValueError(f"logits must have shape (N, {NUM_THRESHOLDS})")
    if levels.ndim != 1 or levels.shape[0] != logits.shape[0] or levels.shape[0] == 0:
        raise ValueError("levels must be a non-empty 1D tensor matching logits batch size")
    y_true = levels.detach().cpu().to(torch.long)
    if bool((y_true < 0).any()) or bool((y_true >= NUM_CLASSES).any()):
        raise ValueError("levels contain an invalid class index")
    pred_idx, _ = predict(logits.detach().cpu().to(torch.float32), thresholds=thresholds)
    return derive_category_metrics(_confusion_from_indices(y_true, pred_idx))


def _candidate_grid() -> tuple[float, ...]:
    values = {
        round(CALIBRATION_GRID_MIN + CALIBRATION_GRID_STEP * idx, 4)
        for idx in range(
            int(round((CALIBRATION_GRID_MAX - CALIBRATION_GRID_MIN) / CALIBRATION_GRID_STEP)) + 1
        )
    }
    values.add(0.5)
    return tuple(sorted(values))


def calibrate_coral_thresholds(
    val_logits: Tensor,
    val_levels: Tensor,
    *,
    passes: int = CALIBRATION_PASSES,
    error_ge_2_limit: float = 0.05,
) -> ThresholdCalibrationResult:
    """Tune the 4 CORAL binary decision thresholds via coordinate ascent on validation."""
    if val_logits.ndim != 2 or val_logits.shape[1] != NUM_THRESHOLDS:
        raise ValueError(f"val_logits must have shape (N, {NUM_THRESHOLDS})")
    if val_levels.ndim != 1 or val_levels.shape[0] != val_logits.shape[0] or val_levels.shape[0] == 0:
        raise ValueError("val_levels must be a non-empty 1D tensor matching val_logits")
    if isinstance(passes, bool) or not isinstance(passes, int) or passes < 1:
        raise ValueError("passes must be a positive integer")
    probs = torch.sigmoid(val_logits.detach().cpu().to(torch.float32))
    y_true = val_levels.detach().cpu().to(torch.long)
    if bool((y_true < 0).any()) or bool((y_true >= NUM_CLASSES).any()):
        raise ValueError("val_levels contain an invalid class index")
    if not bool(torch.isfinite(probs).all()):
        raise ValueError("val_logits must be finite")

    def _evaluate(thresholds: Sequence[float]) -> tuple[float, dict[str, Any]]:
        t = torch.tensor(thresholds, dtype=torch.float32).unsqueeze(0)
        pred_idx = (probs > t).sum(dim=1).to(torch.long)
        metrics = derive_category_metrics(_confusion_from_indices(y_true, pred_idx))
        return gate_aligned_objective(metrics, error_ge_2_limit=error_ge_2_limit), metrics

    grid = _candidate_grid()
    baseline_thresholds = list(DEFAULT_DECISION_THRESHOLDS)
    baseline_score, baseline_metrics = _evaluate(baseline_thresholds)
    best_thresholds = list(baseline_thresholds)
    best_score = baseline_score
    best_metrics = baseline_metrics

    for _ in range(passes):
        changed = False
        for k in range(NUM_THRESHOLDS):
            current_t = best_thresholds[k]
            chosen_t = current_t
            chosen_score = best_score
            chosen_metrics = best_metrics
            for candidate in grid:
                trial = list(best_thresholds)
                trial[k] = candidate
                score, metrics = _evaluate(trial)
                is_better = score > chosen_score + _TIE_EPS
                is_tie = abs(score - chosen_score) <= _TIE_EPS and abs(candidate - 0.5) < abs(
                    chosen_t - 0.5
                )
                if is_better or is_tie:
                    chosen_t = candidate
                    chosen_score = score
                    chosen_metrics = metrics
            if chosen_t != current_t:
                best_thresholds[k] = chosen_t
                best_score = chosen_score
                best_metrics = chosen_metrics
                changed = True
        if not changed:
            break

    if best_score <= baseline_score + _TIE_EPS:
        return ThresholdCalibrationResult(
            thresholds=DEFAULT_DECISION_THRESHOLDS,
            improved=False,
            uncalibrated_objective=baseline_score,
            calibrated_objective=baseline_score,
            uncalibrated_metrics=baseline_metrics,
            calibrated_metrics=baseline_metrics,
        )
    return ThresholdCalibrationResult(
        thresholds=tuple(round(value, 4) for value in best_thresholds),
        improved=True,
        uncalibrated_objective=baseline_score,
        calibrated_objective=best_score,
        uncalibrated_metrics=baseline_metrics,
        calibrated_metrics=best_metrics,
    )
