"""CORAL ordinal ResNet model for Body Condition Score prediction."""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch
from torch import Tensor, nn
from torchvision.models import resnet18

from .constants import NUM_CLASSES, NUM_THRESHOLDS, SCORE_MIN, SCORE_STEP

DEFAULT_DECISION_THRESHOLDS: tuple[float, ...] = (0.5,) * NUM_THRESHOLDS
VALID_CLASS_WEIGHTING_MODES = frozenset({"none", "inverse_freq", "sqrt_inverse"})
VALID_LOSS_REDUCTIONS = frozenset({"sum", "mean"})


def validate_decision_thresholds(
    thresholds: Sequence[float] | Tensor | None,
) -> tuple[float, ...]:
    """Validate and normalize CORAL binary decision thresholds in (0, 1)."""
    if thresholds is None:
        return DEFAULT_DECISION_THRESHOLDS
    if isinstance(thresholds, Tensor):
        if thresholds.ndim != 1 or thresholds.numel() != NUM_THRESHOLDS:
            raise ValueError(f"decision_thresholds must have length {NUM_THRESHOLDS}")
        raw_values: Sequence[object] = thresholds.detach().cpu().tolist()
    elif isinstance(thresholds, Sequence) and not isinstance(
        thresholds, (str, bytes, bytearray)
    ):
        if len(thresholds) != NUM_THRESHOLDS:
            raise ValueError(f"decision_thresholds must have length {NUM_THRESHOLDS}")
        raw_values = thresholds
    else:
        raise ValueError(f"decision_thresholds must be a sequence of length {NUM_THRESHOLDS}")
    validated: list[float] = []
    for raw in raw_values:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError("decision_thresholds entries must be finite numbers in (0, 1)")
        value = float(raw)
        if not math.isfinite(value) or not 0.0 < value < 1.0:
            raise ValueError("decision_thresholds entries must be finite numbers in (0, 1)")
        validated.append(value)
    return tuple(validated)


def compute_class_weights(
    class_counts: Sequence[int],
    mode: str = "none",
) -> Tensor | None:
    """Compute normalized per-class loss weights from training class counts."""
    if mode not in VALID_CLASS_WEIGHTING_MODES:
        raise ValueError(f"unsupported class_weighting mode: {mode!r}")
    if mode == "none":
        return None
    if len(class_counts) != NUM_CLASSES:
        raise ValueError(f"class_counts must contain {NUM_CLASSES} entries")
    counts: list[float] = []
    for raw in class_counts:
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            raise ValueError("class_counts entries must be positive integers")
        counts.append(float(raw))
    total = sum(counts)
    if mode == "inverse_freq":
        raw_weights = [total / (NUM_CLASSES * count) for count in counts]
    else:
        raw_weights = [(total / count) ** 0.5 for count in counts]
    weights = torch.tensor(raw_weights, dtype=torch.float32)
    return weights / weights.mean()


def encode_levels(levels: Tensor, num_classes: int = NUM_CLASSES) -> Tensor:
    """Encode class indices into CORAL cumulative binary targets."""
    if levels.ndim != 1:
        raise ValueError("levels must be a one-dimensional tensor")
    if levels.numel() and (levels.min() < 0 or levels.max() >= num_classes):
        raise ValueError("levels contain an invalid class index")
    thresholds = torch.arange(num_classes - 1, device=levels.device)
    return (levels.to(torch.long).unsqueeze(1) > thresholds).to(torch.float32)


def coral_loss(
    logits: Tensor,
    levels: Tensor,
    *,
    reduction: str = "sum",
    class_weights: Tensor | None = None,
    threshold_weights: Tensor | None = None,
) -> Tensor:
    """Return summed or mean BCE loss over the CORAL binary ranking tasks."""
    if logits.ndim != 2 or logits.shape[1] != NUM_THRESHOLDS:
        raise ValueError(f"logits must have shape (batch, {NUM_THRESHOLDS})")
    if reduction not in VALID_LOSS_REDUCTIONS:
        raise ValueError(f"unsupported reduction: {reduction!r}")
    targets = encode_levels(levels.to(logits.device))
    if reduction == "sum" and class_weights is None and threshold_weights is None:
        return nn.functional.binary_cross_entropy_with_logits(
            logits, targets.to(dtype=logits.dtype), reduction="sum"
        )
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, targets.to(dtype=logits.dtype), reduction="none"
    )
    if threshold_weights is not None:
        if threshold_weights.ndim != 1 or threshold_weights.numel() != NUM_THRESHOLDS:
            raise ValueError(f"threshold_weights must have shape ({NUM_THRESHOLDS},)")
        if not bool(torch.isfinite(threshold_weights).all()) or bool((threshold_weights < 0).any()):
            raise ValueError("threshold_weights must be finite and non-negative")
        bce = bce * threshold_weights.to(device=logits.device, dtype=logits.dtype).unsqueeze(0)
    per_sample = bce.sum(dim=1)
    if class_weights is not None:
        if class_weights.ndim != 1 or class_weights.numel() != NUM_CLASSES:
            raise ValueError(f"class_weights must have shape ({NUM_CLASSES},)")
        if not bool(torch.isfinite(class_weights).all()) or bool((class_weights <= 0).any()):
            raise ValueError("class_weights must be finite and positive")
        sample_weights = class_weights.to(device=logits.device, dtype=logits.dtype)[
            levels.to(device=logits.device, dtype=torch.long)
        ]
        weighted = per_sample * sample_weights
        if reduction == "sum":
            return weighted.sum()
        return weighted.sum() / sample_weights.sum().clamp_min(1e-12)
    return per_sample.sum() if reduction == "sum" else per_sample.mean()


def predict(
    logits: Tensor,
    thresholds: Sequence[float] | Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Convert CORAL logits to class indices and BCS categories."""
    if logits.ndim != 2 or logits.shape[1] != NUM_THRESHOLDS:
        raise ValueError(f"logits must have shape (batch, {NUM_THRESHOLDS})")
    probs = torch.sigmoid(logits)
    if thresholds is None:
        class_idx = (probs > 0.5).sum(dim=1).to(torch.long)
    else:
        validated = validate_decision_thresholds(thresholds)
        threshold_tensor = torch.tensor(
            validated, device=logits.device, dtype=probs.dtype
        ).unsqueeze(0)
        class_idx = (probs > threshold_tensor).sum(dim=1).to(torch.long)
    categories = SCORE_MIN + SCORE_STEP * class_idx.to(dtype=logits.dtype)
    return class_idx, categories


class CORALHead(nn.Module):
    """One shared feature weight and monotonically ordered thresholds."""

    def __init__(self, in_features: int, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, in_features))
        self.bias_1 = nn.Parameter(torch.zeros(1))
        self.raw_deltas = nn.Parameter(torch.zeros(max(0, num_classes - 2)))
        nn.init.normal_(self.weight, mean=0.0, std=0.01)

    def ordered_biases(self) -> Tensor:
        """Return b_1 ... b_K-1 with strictly increasing thresholds."""
        increments = nn.functional.softplus(self.raw_deltas)
        if not increments.numel():
            return self.bias_1
        following = self.bias_1 + torch.cumsum(increments, dim=0)
        return torch.cat((self.bias_1, following))

    @property
    def biases(self) -> Tensor:
        """Expose the current ordered thresholds for inspection."""
        return self.ordered_biases()

    def forward(self, features: Tensor) -> Tensor:
        # Increasing thresholds become decreasing logits for y_k = 1[c > k].
        shared_score = features @ self.weight.t()
        return shared_score - self.ordered_biases().unsqueeze(0)


class BCSOrdinalModel(nn.Module):
    """ImageNet-pretrained ResNet18 with a rank-consistent CORAL head."""

    def __init__(self, *, pretrained: bool = True, dropout: float = 0.0) -> None:
        super().__init__()
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise ValueError("dropout must be a finite number in [0.0, 1.0)")
        dropout_p = float(dropout)
        if not math.isfinite(dropout_p) or not 0.0 <= dropout_p < 1.0:
            raise ValueError("dropout must be a finite number in [0.0, 1.0)")
        weights = "IMAGENET1K_V1" if pretrained else None
        backbone = resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.dropout: nn.Module = (
            nn.Dropout(p=dropout_p) if dropout_p > 0.0 else nn.Identity()
        )
        self.head = CORALHead(in_features, NUM_CLASSES)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.dropout(self.backbone(x)))

    def predict(
        self,
        x: Tensor,
        thresholds: Sequence[float] | Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Predict from images, or directly from logits shaped (B, 4)."""
        logits = x if x.ndim == 2 and x.shape[1] == NUM_THRESHOLDS else self(x)
        return predict(logits, thresholds=thresholds)
