"""Tests for weighted CORAL loss, dropout, field augmentations, selection, and calibration."""
from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import train_bcs_ordinal  # noqa: E402
from vacca_bcs.calibration import calibrate_coral_thresholds, metrics_from_logits  # noqa: E402
from vacca_bcs.category_snapshot import (  # noqa: E402
    SNAPSHOT_SCHEMA_VERSION_V2,
    build_category_snapshot,
)
from vacca_bcs.category_split_plan import create_category_split_plan  # noqa: E402
from vacca_bcs.constants import (  # noqa: E402
    BCS_CLASS_SCORES,
    BCS_DOMAIN_ID,
    CHECKPOINT_SCHEMA_VERSION,
    CHECKPOINT_SCHEMA_VERSION_V2,
    CLASS_NAMES,
    NUM_CLASSES,
    NUM_THRESHOLDS,
    SCORE_BASE,
    SCORE_MAX,
    SCORE_MIN,
    SCORE_STEP,
)
from vacca_bcs.dataset import (  # noqa: E402
    AUGMENTATION_PROFILE_BASELINE,
    AUGMENTATION_PROFILE_FIELD_CHUTE,
    build_transforms,
)
from vacca_bcs.local_source import (  # noqa: E402
    LOCAL_BCS_MAPPING,
    LOCAL_SOURCE_SCHEMA,
    LocalSourceROIMaterializer,
    scan_local_source,
)
from vacca_bcs.model import (  # noqa: E402
    BCSOrdinalModel,
    DEFAULT_DECISION_THRESHOLDS,
    compute_class_weights,
    coral_loss,
    encode_levels,
    predict,
    validate_decision_thresholds,
)
from vacca_bcs.roi import (  # noqa: E402
    BBOX_SOURCE_XML_SIDECAR,
    INPUT_MODE_ROI_BBOX,
    InputPreprocessing,
)
from vacca_bcs.serving import (  # noqa: E402
    BCSCheckpointLoadError,
    BCSInferenceService,
    BCSLineageMetadata,
    LoadedBCSModel,
    _validate_checkpoint,
    load_bcs_model,
)
from vacca_bcs.source_plan import normalize_local_source_scan  # noqa: E402


def _make_jpeg(size: tuple[int, int] = (120, 90), color: tuple[int, int, int] = (70, 120, 150)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _make_voc_xml(label: str, box: tuple[int, int, int, int], size: tuple[int, int] = (120, 90)) -> bytes:
    w, h = size
    x1, y1, x2, y2 = box
    return (
        f"<annotation><size><width>{w}</width><height>{h}</height><depth>3</depth></size>"
        f"<object><name>{label}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
        f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object></annotation>"
    ).encode("utf-8")


def _create_mini_roi_snapshot(tmp_path: Path, *, per_class: int = 10) -> Path:
    data_root = tmp_path / "data"
    dataset = data_root / "bcs" / "dataset"
    for idx, label in enumerate(("3.25", "3.5", "3.75", "4.0", "4.25"), 1):
        folder = dataset / label
        folder.mkdir(parents=True)
        for view in range(1, per_class + 1):
            stem = f"GS_{1000 + idx * 100 + view}_1"
            (folder / f"{stem}.jpg").write_bytes(
                _make_jpeg((120, 90), (40 * idx, (23 * view) % 256, 100))
            )
            (folder / f"{stem}.xml").write_bytes(_make_voc_xml(label, (20, 10, 100, 80)))
    scan = scan_local_source(
        dataset, LOCAL_BCS_MAPPING, approved_roots=(data_root,), parse_roi_xml=True
    )
    split = create_category_split_plan(normalize_local_source_scan(scan), seed=42)
    out_dir = data_root / "bcs-category-roi-v1"
    prep = InputPreprocessing(
        mode=INPUT_MODE_ROI_BBOX, margin=0.10, bbox_source=BBOX_SOURCE_XML_SIDECAR
    )
    build_category_snapshot(
        split,
        out_dir,
        LocalSourceROIMaterializer(scan, margin=0.10),
        approved_roots=(data_root,),
        input_preprocessing=prep,
    )
    return out_dir


def _build_v2_checkpoint(
    preprocessing: InputPreprocessing,
    *,
    decision_thresholds: object | None = None,
    include_thresholds: bool = False,
) -> dict[str, object]:
    run_id = "a" * 32
    config_sha = "b" * 64
    split_id = "c" * 64
    manifest_sha = "d" * 64
    mapping = dict(LOCAL_BCS_MAPPING.entries)
    model = BCSOrdinalModel(pretrained=False)
    ckpt: dict[str, object] = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION_V2,
        "domain_id": BCS_DOMAIN_ID,
        "source_schema": LOCAL_SOURCE_SCHEMA,
        "classes": list(CLASS_NAMES),
        "class_mapping": {name: i for i, name in enumerate(CLASS_NAMES)},
        "score_min": SCORE_MIN,
        "score_max": SCORE_MAX,
        "score_base": SCORE_BASE,
        "score_step": SCORE_STEP,
        "num_classes": NUM_CLASSES,
        "num_thresholds": NUM_THRESHOLDS,
        "snapshot_schema": SNAPSHOT_SCHEMA_VERSION_V2,
        "snapshot_identity": split_id,
        "dataset_manifest_digest": manifest_sha,
        "run_id": run_id,
        "config_sha256": config_sha,
        "observed_classes": list(BCS_CLASS_SCORES),
        "missing_classes": [],
        "source_identity_scheme": "local-path-sha256-v1",
        "source_mapping": mapping,
        "input_preprocessing": preprocessing.to_dict(),
        "config": {"imgsz": 64},
        "provenance": {
            "run_id": run_id,
            "config_sha256": config_sha,
            "domain_id": BCS_DOMAIN_ID,
            "source_schema": LOCAL_SOURCE_SCHEMA,
            "identity_scheme": "local-path-sha256-v1",
            "mapping": mapping,
            "dataset_manifest": {
                "schema_version": SNAPSHOT_SCHEMA_VERSION_V2,
                "source_schema": LOCAL_SOURCE_SCHEMA,
                "identity_scheme": "local-path-sha256-v1",
                "mapping": mapping,
                "observed_classes": list(BCS_CLASS_SCORES),
                "missing_classes": [],
                "split_identity": split_id,
                "sha256": manifest_sha,
                "input_preprocessing": preprocessing.to_dict(),
            },
        },
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if include_thresholds:
        ckpt["decision_thresholds"] = decision_thresholds
    return ckpt


# --- 1. coral_loss and class weighting ---


def test_coral_loss_reductions_and_class_weights() -> None:
    torch.manual_seed(7)
    logits = torch.randn(4, NUM_THRESHOLDS)
    levels = torch.tensor([0, 2, 2, 4])

    default_loss = coral_loss(logits, levels)
    expected_sum = F.binary_cross_entropy_with_logits(
        logits, encode_levels(levels), reduction="sum"
    )
    assert torch.allclose(default_loss, expected_sum, atol=1e-6)

    mean_loss = coral_loss(logits, levels, reduction="mean")
    doubled_mean = coral_loss(
        torch.cat([logits, logits], dim=0),
        torch.cat([levels, levels], dim=0),
        reduction="mean",
    )
    assert torch.allclose(mean_loss, doubled_mean, atol=1e-6)
    assert torch.allclose(mean_loss, default_loss / 4.0, atol=1e-6)

    assert compute_class_weights([10, 20, 30, 20, 10], mode="none") is None
    inv = compute_class_weights([10, 40, 40, 40, 10], mode="inverse_freq")
    sqrt_inv = compute_class_weights([10, 40, 40, 40, 10], mode="sqrt_inverse")
    assert inv is not None and sqrt_inv is not None
    assert inv[0] > inv[2] and inv[4] == pytest.approx(inv[0])
    assert sqrt_inv[0] > sqrt_inv[2] and sqrt_inv[0] < inv[0]

    weighted_mean = coral_loss(logits, levels, reduction="mean", class_weights=inv)
    assert torch.isfinite(weighted_mean) and weighted_mean.item() > 0.0

    with pytest.raises(ValueError):
        compute_class_weights([10, 0, 10, 10, 10], mode="inverse_freq")
    with pytest.raises(ValueError):
        compute_class_weights([10, 10, 10, 10, 10], mode="unknown")
    with pytest.raises(ValueError):
        coral_loss(logits, levels, reduction="invalid")


# --- 2. Dropout state_dict compatibility ---


def test_model_dropout_keeps_state_dict_compatibility() -> None:
    torch.manual_seed(11)
    base = BCSOrdinalModel(pretrained=False, dropout=0.0).eval()
    dropped = BCSOrdinalModel(pretrained=False, dropout=0.25).eval()
    assert list(base.state_dict().keys()) == list(dropped.state_dict().keys())
    dropped.load_state_dict(base.state_dict(), strict=True)

    x = torch.randn(2, 3, 64, 64)
    with torch.inference_mode():
        assert torch.allclose(base(x), dropped(x), atol=1e-6)

    with pytest.raises(ValueError):
        BCSOrdinalModel(pretrained=False, dropout=1.0)


# --- 3. Augmentation profiles ---


def test_field_chute_augmentation_profile_and_deterministic_val() -> None:
    img = Image.new("RGB", (96, 72), (100, 140, 180))
    train_tf = build_transforms(
        64, train=True, augmentation_profile=AUGMENTATION_PROFILE_FIELD_CHUTE
    )
    out = train_tf(img)
    assert out.shape == (3, 64, 64)
    assert torch.isfinite(out).all()

    val_base = build_transforms(
        64, train=False, augmentation_profile=AUGMENTATION_PROFILE_BASELINE
    )
    val_field = build_transforms(
        64, train=False, augmentation_profile=AUGMENTATION_PROFILE_FIELD_CHUTE
    )
    assert torch.allclose(val_base(img), val_field(img), atol=1e-7)

    with pytest.raises(ValueError):
        build_transforms(64, train=True, augmentation_profile="nonexistent")


# --- 4. Threshold calibration ---


def test_threshold_calibration_improves_centrally_biased_logits() -> None:
    # Construct logits where true classes 0..4 have shifted probability cutoffs:
    # at 0.5, extreme classes 0 and 4 collapse into neighbors, while tuned thresholds recover them.
    per_class = 40
    levels = torch.repeat_interleave(torch.arange(NUM_CLASSES), per_class)
    # Scores per class: 0->-2.0, 1->-0.2, 2->0.5, 3->1.2, 4->2.0
    score_map = torch.tensor([-2.0, -0.2, 0.5, 1.2, 2.0])
    base_scores = score_map[levels].unsqueeze(1)
    # Biases push outer boundaries inward so p=0.5 under-predicts extremes 0 and 4.
    biases = torch.tensor([[-0.2, 0.1, 0.9, 2.8]])
    logits = base_scores - biases

    uncal = metrics_from_logits(logits, levels)
    result = calibrate_coral_thresholds(logits, levels)
    assert result.improved is True
    assert len(result.thresholds) == NUM_THRESHOLDS
    assert all(0.0 < t < 1.0 for t in result.thresholds)
    assert result.calibrated_objective > result.uncalibrated_objective
    assert result.calibrated_metrics["macro_f1"] > uncal["macro_f1"]


def test_threshold_calibration_keeps_defaults_when_already_optimal() -> None:
    levels = torch.repeat_interleave(torch.arange(NUM_CLASSES), 20)
    thresholds = torch.arange(NUM_THRESHOLDS, dtype=torch.float32)
    targets = (levels.unsqueeze(1) > thresholds).to(torch.float32)
    logits = targets * 10.0 - 5.0  # sigmoid ~ 0.0067 or 0.9933

    result = calibrate_coral_thresholds(logits, levels)
    assert result.improved is False
    assert result.thresholds == DEFAULT_DECISION_THRESHOLDS


# --- 5. Serving threshold validation and inference parity ---


def test_serving_validates_and_applies_decision_thresholds() -> None:
    prep = InputPreprocessing(
        mode=INPUT_MODE_ROI_BBOX, margin=0.10, bbox_source=BBOX_SOURCE_XML_SIDECAR
    )
    custom = (0.35, 0.45, 0.55, 0.65)
    ckpt_v2 = _build_v2_checkpoint(prep, decision_thresholds=list(custom), include_thresholds=True)
    _, validated_prep, validated_thresholds = _validate_checkpoint(ckpt_v2)
    assert validated_prep == prep
    assert validated_thresholds == custom

    # Reject decision_thresholds on v1 checkpoints.
    bad_v1 = _build_v2_checkpoint(prep, decision_thresholds=list(custom), include_thresholds=True)
    bad_v1["checkpoint_schema_version"] = CHECKPOINT_SCHEMA_VERSION
    bad_v1["snapshot_schema"] = "bcs-category-snapshot-v1"
    with pytest.raises(BCSCheckpointLoadError):
        _validate_checkpoint(bad_v1)

    # Reject invalid thresholds on v2 checkpoints.
    for bad in ([0.5, 0.5, 0.5], [0.0, 0.5, 0.5, 0.5], [1.0, 0.5, 0.5, 0.5], [True, 0.5, 0.5, 0.5]):
        bad_v2 = _build_v2_checkpoint(prep, decision_thresholds=bad, include_thresholds=True)
        with pytest.raises(BCSCheckpointLoadError):
            _validate_checkpoint(bad_v2)

    # Verify BCSInferenceService matches vacca_bcs.model.predict with custom thresholds.
    torch.manual_seed(3)
    model = BCSOrdinalModel(pretrained=False).eval()
    lineage = BCSLineageMetadata(
        checkpoint_schema_version=CHECKPOINT_SCHEMA_VERSION_V2,
        domain_id=BCS_DOMAIN_ID,
        snapshot_schema=SNAPSHOT_SCHEMA_VERSION_V2,
        snapshot_identity="c" * 64,
        dataset_manifest_digest="d" * 64,
        run_id="a" * 32,
        source_schema=LOCAL_SOURCE_SCHEMA,
        source_identity_scheme="local-path-sha256-v1",
        source_mapping=tuple(sorted(LOCAL_BCS_MAPPING.entries)),
        observed_classes=BCS_CLASS_SCORES,
        missing_classes=(),
    )
    loaded = LoadedBCSModel(
        model=model,
        imgsz=64,
        device=torch.device("cpu"),
        lineage=lineage,
        input_preprocessing=prep,
        decision_thresholds=(0.1, 0.1, 0.1, 0.1),
    )
    service = BCSInferenceService(loaded)
    img_bytes = _make_jpeg((120, 90))
    tensor = service._prepare(img_bytes, roi_bbox=(10, 10, 110, 80))
    with torch.inference_mode():
        logits = model(tensor)
    expected_idx, _ = predict(logits, thresholds=(0.1, 0.1, 0.1, 0.1))
    result = service.infer(img_bytes, roi_bbox=(10, 10, 110, 80))
    assert result.bcs_category == int(expected_idx.item()) + 1
    assert validate_decision_thresholds(None) == DEFAULT_DECISION_THRESHOLDS


# --- 6. End-to-end mini training + calibration + worker guard ---


def test_config_worker_guard_and_roi_yaml_loading(tmp_path: Path) -> None:
    roi_cfg = train_bcs_ordinal.load_config(ROOT / "configs" / "training_bcs_category_roi.yaml")
    assert roi_cfg["loss_reduction"] == "mean"
    assert roi_cfg["class_weighting"] == "sqrt_inverse"
    assert roi_cfg["augmentation_profile"] == "field_chute"
    assert roi_cfg["dropout"] == 0.2
    assert roi_cfg["selection_metric"] == "val_macro_f1"
    assert roi_cfg["calibrate_thresholds"] is True
    assert roi_cfg["allow_non_deterministic_workers"] is False

    base = dict(roi_cfg)
    base.pop("_config_path", None)
    base["num_workers"] = 1
    disallowed = tmp_path / "disallowed.yaml"
    disallowed.write_text(yaml.safe_dump(base), encoding="utf-8")
    with pytest.raises(ValueError, match="num_workers must be 0"):
        train_bcs_ordinal.load_config(disallowed)

    base["allow_non_deterministic_workers"] = True
    base["num_workers"] = 2
    allowed = tmp_path / "allowed.yaml"
    allowed.write_text(yaml.safe_dump(base), encoding="utf-8")
    loaded = train_bcs_ordinal.load_config(allowed)
    assert loaded["num_workers"] == 2
    assert loaded["allow_non_deterministic_workers"] is True


def test_mini_roi_training_calibration_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_dir = _create_mini_roi_snapshot(tmp_path, per_class=10)
    output_dir = tmp_path / "outputs" / "mini-roi-run"
    config = {
        "data_root": str(snapshot_dir),
        "output_dir": str(output_dir),
        "epochs": 2,
        "batch_size": 8,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "AdamW",
        "lr_schedule": "cosine",
        "warmup_epochs": 1,
        "patience": 2,
        "num_workers": 0,
        "val_num_workers": 0,
        "val_seed": 43,
        "progress_every_batches": 5,
        "imgsz": 64,
        "device": "cpu",
        "seed": 42,
        "loss_reduction": "mean",
        "class_weighting": "sqrt_inverse",
        "augmentation_profile": "field_chute",
        "dropout": 0.2,
        "selection_metric": "val_macro_f1",
        "calibrate_thresholds": True,
        "allow_non_deterministic_workers": False,
    }

    config_path = tmp_path / "mini-roi.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    loaded_config = train_bcs_ordinal.load_config(config_path)

    # Avoid downloading ImageNet weights during unit tests.
    monkeypatch.setattr(
        train_bcs_ordinal,
        "BCSOrdinalModel",
        lambda *, pretrained=True, dropout=0.0: BCSOrdinalModel(
            pretrained=False, dropout=dropout
        ),
    )

    outcome = train_bcs_ordinal.train(
        loaded_config,
        approved_data_roots=(tmp_path / "data",),
        approved_output_roots=(tmp_path / "outputs",),
    )
    run_info = outcome["run_info"]
    assert "calibration" in run_info["best_checkpoint"]
    cal = run_info["best_checkpoint"]["calibration"]
    assert len(cal["decision_thresholds"]) == NUM_THRESHOLDS
    assert outcome["test_metrics"]["decision_thresholds"] == cal["decision_thresholds"]
    assert run_info["test_metrics"]["decision_thresholds"] == cal["decision_thresholds"]

    best_path = Path(run_info["best_checkpoint"]["path"])
    best_sha = run_info["best_checkpoint"]["sha256"]
    loaded = load_bcs_model(
        best_path,
        device="cpu",
        expected_sha256=best_sha,
        approved_roots=(tmp_path / "outputs",),
    )
    assert loaded.decision_thresholds == tuple(cal["decision_thresholds"])
    assert loaded.input_preprocessing.mode == INPUT_MODE_ROI_BBOX

    # Ensure checkpoint_set.json agrees with the calibrated best.pt digest.
    ckpt_set = json.loads((output_dir / "weights" / "checkpoint_set.json").read_text(encoding="utf-8"))
    assert ckpt_set["best"]["sha256"] == best_sha
