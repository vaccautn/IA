"""Tests for the XML ROI cropping pipeline and YOLO inference parity."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import threading
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_bcs_category  # noqa: E402
import train_bcs_ordinal  # noqa: E402
from vacca_api import main as api_main  # noqa: E402
from vacca_api.bcs_runtime import BCSRuntime, BCSRuntimeStatus  # noqa: E402
from vacca_api.schemas import BoundingBox as APIBoundingBox, Detection  # noqa: E402
from vacca_bcs.category_snapshot import (  # noqa: E402
    SNAPSHOT_SCHEMA_VERSION_V2,
    CategorySnapshotManifestError,
    build_category_snapshot,
    load_category_snapshot_manifest,
    validate_category_snapshot_manifest,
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
from vacca_bcs.dataset import build_transforms  # noqa: E402
from vacca_bcs.local_source import (  # noqa: E402
    LOCAL_BCS_MAPPING,
    LOCAL_SOURCE_SCHEMA,
    LocalSourceROIMaterializer,
    LocalSourceScanError,
    scan_local_source,
)
from vacca_bcs.model import BCSOrdinalModel  # noqa: E402
from vacca_bcs.roi import (  # noqa: E402
    BBOX_SOURCE_XML_SIDECAR,
    BoundingBox,
    EXCLUSION_AMBIGUOUS_ROI,
    INPUT_MODE_ROI_BBOX,
    InputPreprocessing,
    ROIAmbiguousError,
    ROIError,
    ROIParseError,
    box_iou,
    clamp_bbox,
    crop_roi_image,
    expand_bbox,
    parse_pascal_voc_roi,
    validate_input_preprocessing,
)
from vacca_bcs.serving import (  # noqa: E402
    BCSCheckpointLoadError,
    BCSInferenceInputError,
    BCSInferenceService,
    BCSLineageMetadata,
    LoadedBCSModel,
    _validate_checkpoint,
)
from vacca_bcs.source_plan import normalize_local_source_scan  # noqa: E402
from vacca_video.bcs import VideoBCSCoordinator  # noqa: E402


def _make_jpeg(size: tuple[int, int] = (200, 120), color: tuple[int, int, int] = (80, 120, 160)) -> bytes:
    image = Image.new("RGB", size, color)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def _make_voc_xml(
    label: str,
    boxes: list[tuple[int, int, int, int]],
    size: tuple[int, int] = (200, 120),
) -> bytes:
    width, height = size
    objects = "\n".join(
        f"""  <object>
    <name>{label}</name>
    <bndbox>
      <xmin>{x1}</xmin>
      <ymin>{y1}</ymin>
      <xmax>{x2}</xmax>
      <ymax>{y2}</ymax>
    </bndbox>
  </object>"""
        for x1, y1, x2, y2 in boxes
    )
    return (
        f"""<annotation>
  <size>
    <width>{width}</width>
    <height>{height}</height>
    <depth>3</depth>
  </size>
{objects}
</annotation>""".encode("utf-8")
    )


def _create_synthetic_dataset(
    root: Path, *, include_ambiguous: bool = False, per_class: int = 3
) -> Path:
    dataset = root / "data" / "bcs" / "dataset"
    labels = ("3.25", "3.5", "3.75", "4.0", "4.25")
    for idx, label in enumerate(labels, 1):
        folder = dataset / label
        folder.mkdir(parents=True)
        for view in range(1, per_class + 1):
            stem = f"GS_{1000 + idx * 100 + view}_1"
            image_bytes = _make_jpeg((200, 120), (30 * idx, (20 * view) % 256, 90))
            (folder / f"{stem}.jpg").write_bytes(image_bytes)
            # Include an OOB ymax on one sample to verify clamping end-to-end.
            ymax = 128 if (idx == 1 and view == 1) else 100
            xml_bytes = _make_voc_xml(label, [(40, 20, 140, ymax)], size=(200, 120))
            (folder / f"{stem}.xml").write_bytes(xml_bytes)
    # Add a near-duplicate multi-object XML (IoU >= 0.80) that should merge cleanly.
    dup_folder = dataset / "3.75"
    (dup_folder / "GS_2001_1.jpg").write_bytes(_make_jpeg((200, 120), (10, 200, 50)))
    (dup_folder / "GS_2001_1.xml").write_bytes(
        _make_voc_xml("3.75", [(40, 20, 140, 100), (41, 21, 141, 101)], size=(200, 120))
    )
    if include_ambiguous:
        # Disjoint boxes matching the YM_1730_1.xml pattern (IoU == 0.0).
        amb_folder = dataset / "3.25"
        (amb_folder / "YM_1730_1.jpg").write_bytes(_make_jpeg((1024, 576), (120, 40, 40)))
        (amb_folder / "YM_1730_1.xml").write_bytes(
            _make_voc_xml(
                "3.25",
                [(357, 80, 495, 191), (262, 324, 468, 518)],
                size=(1024, 576),
            )
        )
    return dataset


# --- 1. vacca_bcs.roi tests ---


def test_clamp_and_expand_bbox_handles_oob_and_rejects_degenerate() -> None:
    clamped = clamp_bbox(-5, 332, 651, 582, 1024, 576)
    assert clamped == BoundingBox(0, 332, 651, 576)

    expanded = expand_bbox(BoundingBox(100, 100, 200, 200), 300, 300, 0.10)
    assert expanded == BoundingBox(90, 90, 210, 210)

    with pytest.raises(ROIError):
        clamp_bbox(50, 50, 50, 100, 200, 200)
    with pytest.raises(ROIError):
        clamp_bbox(50, 50, 100, 40, 200, 200)
    with pytest.raises(ROIError):
        expand_bbox(BoundingBox(10, 10, 20, 20), 100, 100, 0.75)


def test_crop_roi_image_applies_margin_and_clamping() -> None:
    image = Image.new("RGB", (200, 120), (10, 20, 30))
    cropped, applied = crop_roi_image(image, [40, 20, 140, 100], margin=0.10)
    try:
        assert applied == BoundingBox(30, 12, 150, 108)
        assert cropped.size == (120, 96)
    finally:
        cropped.close()


def test_parse_pascal_voc_roi_cases() -> None:
    # Single valid box with OOB ymax gets clamped.
    xml_oob = _make_voc_xml("3.25", [(168, 332, 651, 582)], size=(1024, 576))
    assert parse_pascal_voc_roi(xml_oob, expected_label="3.25") == BoundingBox(168, 332, 651, 576)

    # Label mismatch fails.
    with pytest.raises(ROIParseError):
        parse_pascal_voc_roi(xml_oob, expected_label="3.5")

    # Zero objects fail.
    xml_empty = _make_voc_xml("3.25", [], size=(200, 120))
    with pytest.raises(ROIParseError):
        parse_pascal_voc_roi(xml_empty, expected_label="3.25")

    # DOCTYPE / ENTITY forbidden.
    with pytest.raises(ROIParseError):
        parse_pascal_voc_roi(b"<!DOCTYPE foo [<!ENTITY x 'bar'>]><annotation/>")

    # Two near-duplicate boxes merge to enclosing union.
    xml_dup = _make_voc_xml("3.25", [(344, 84, 743, 398), (344, 83, 741, 396)], size=(1024, 576))
    merged = parse_pascal_voc_roi(xml_dup, expected_label="3.25")
    assert merged == BoundingBox(344, 83, 743, 398)
    assert box_iou(BoundingBox(344, 84, 743, 398), BoundingBox(344, 83, 741, 396)) >= 0.9

    # Two disjoint boxes raise ROIAmbiguousError.
    xml_disjoint = _make_voc_xml(
        "3.25",
        [(357, 80, 495, 191), (262, 324, 468, 518)],
        size=(1024, 576),
    )
    with pytest.raises(ROIAmbiguousError):
        parse_pascal_voc_roi(xml_disjoint, expected_label="3.25")


def test_validate_input_preprocessing_strict_rules() -> None:
    assert validate_input_preprocessing(None).mode == "full_frame"
    roi = validate_input_preprocessing(
        {"mode": "roi_bbox", "margin": 0.10, "bbox_source": "xml_sidecar"}
    )
    assert roi == InputPreprocessing(
        mode=INPUT_MODE_ROI_BBOX, margin=0.10, bbox_source=BBOX_SOURCE_XML_SIDECAR
    )
    with pytest.raises(ROIError):
        validate_input_preprocessing({"mode": "full_frame", "margin": 0.10, "bbox_source": None})
    with pytest.raises(ROIError):
        validate_input_preprocessing({"mode": "roi_bbox", "margin": 0.10, "extra": 1})


# --- 2. local_source + snapshot v2 + CLI tests ---


def test_scan_local_source_roi_xml_and_ambiguous_quarantine(tmp_path: Path) -> None:
    dataset = _create_synthetic_dataset(tmp_path, include_ambiguous=True)
    data_root = tmp_path / "data"
    scan = scan_local_source(
        dataset,
        LOCAL_BCS_MAPPING,
        approved_roots=(data_root,),
        parse_roi_xml=True,
    )
    assert len(scan.records) == 16
    assert all(record.roi_bbox is not None for record in scan.records)
    assert len(scan.exclusions) == 1
    assert scan.exclusions[0].reason == EXCLUSION_AMBIGUOUS_ROI
    assert scan.exclusions[0].relative_path == "3.25/YM_1730_1.jpg"

    # Missing paired XML fails when parse_roi_xml=True.
    (dataset / "3.25" / "GS_1101_1.xml").unlink()
    with pytest.raises(LocalSourceScanError, match="missing paired XML"):
        scan_local_source(
            dataset,
            LOCAL_BCS_MAPPING,
            approved_roots=(data_root,),
            parse_roi_xml=True,
        )


def test_snapshot_v2_build_validate_and_cli(tmp_path: Path) -> None:
    dataset = _create_synthetic_dataset(tmp_path, include_ambiguous=True)
    data_root = tmp_path / "data"
    out_dir = data_root / "bcs-category-roi-v1"

    scan = scan_local_source(
        dataset, LOCAL_BCS_MAPPING, approved_roots=(data_root,), parse_roi_xml=True
    )
    plan = normalize_local_source_scan(scan)
    split = create_category_split_plan(plan, seed=42)
    preprocessing = InputPreprocessing(
        mode=INPUT_MODE_ROI_BBOX, margin=0.10, bbox_source=BBOX_SOURCE_XML_SIDECAR
    )
    snapshot = build_category_snapshot(
        split,
        out_dir,
        LocalSourceROIMaterializer(scan, margin=0.10),
        approved_roots=(data_root,),
        input_preprocessing=preprocessing,
    )
    manifest = load_category_snapshot_manifest(out_dir / "manifest.json")
    assert manifest["manifest_schema_version"] == SNAPSHOT_SCHEMA_VERSION_V2
    assert manifest["input_preprocessing"] == preprocessing.to_dict()
    assert len(manifest["records"]) == 16
    assert len(manifest["exclusions"]) == 1
    assert manifest["exclusions"][0]["reason"] == EXCLUSION_AMBIGUOUS_ROI

    # Verify cropped images exist and match recorded cropped sha256 != source_sha256.
    sample = manifest["records"][0]
    cropped_bytes = (out_dir / sample["relative_path"]).read_bytes()
    assert hashlib.sha256(cropped_bytes).hexdigest() == sample["sha256"]
    assert sample["source_sha256"] != sample["sha256"]
    with Image.open(BytesIO(cropped_bytes)) as img:
        x1, y1, x2, y2 = sample["roi_bbox"]
        assert img.size == (x2 - x1, y2 - y1)

    # Invalid input_preprocessing or tampered source_sha256 fails validation.
    bad_margin = json.loads(snapshot.manifest_json)
    bad_margin["input_preprocessing"]["margin"] = 0.99
    with pytest.raises(CategorySnapshotManifestError):
        validate_category_snapshot_manifest(bad_margin)

    bad_mode = json.loads(snapshot.manifest_json)
    bad_mode["input_preprocessing"]["mode"] = "full_frame"
    bad_mode["input_preprocessing"]["margin"] = 0.0
    bad_mode["input_preprocessing"]["bbox_source"] = None
    with pytest.raises(CategorySnapshotManifestError):
        validate_category_snapshot_manifest(bad_mode)

    bad_src = json.loads(snapshot.manifest_json)
    bad_src["records"][0]["source_sha256"] = "0" * 64
    with pytest.raises(CategorySnapshotManifestError):
        validate_category_snapshot_manifest(bad_src)

    # CLI end-to-end check.
    cli_out = data_root / "bcs-category-roi-cli"
    buf = BytesIO()
    from io import TextIOWrapper

    stdout = TextIOWrapper(buf, encoding="utf-8")
    exit_code = build_bcs_category.main(
        [
            "--local-root",
            str(dataset),
            "--output",
            str(cli_out),
            "--roi-mode",
            "xml_bbox",
            "--roi-margin",
            "0.10",
        ],
        root=tmp_path,
        stdout=stdout,
    )
    stdout.flush()
    assert exit_code == 0
    summary = json.loads(buf.getvalue().decode("utf-8"))
    assert summary["snapshot_schema"] == SNAPSHOT_SCHEMA_VERSION_V2
    assert summary["input_preprocessing"]["mode"] == "roi_bbox"
    assert summary["exclusion_reason_counts"] == {EXCLUSION_AMBIGUOUS_ROI: 1}


# --- 3. Trainer lineage + Checkpoint v2 + serving parity ---


def _build_v2_checkpoint(preprocessing: InputPreprocessing) -> dict[str, object]:
    run_id = "a" * 32
    config_sha = "b" * 64
    split_id = "c" * 64
    manifest_sha = "d" * 64
    mapping = dict(LOCAL_BCS_MAPPING.entries)
    model = BCSOrdinalModel(pretrained=False)
    return {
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


def test_checkpoint_v1_v2_validation_and_trainer_lineage() -> None:
    prep = InputPreprocessing(
        mode=INPUT_MODE_ROI_BBOX, margin=0.10, bbox_source=BBOX_SOURCE_XML_SIDECAR
    )
    ckpt_v2 = _build_v2_checkpoint(prep)
    validated, validated_prep, _ = _validate_checkpoint(ckpt_v2)
    assert validated["checkpoint_schema_version"] == CHECKPOINT_SCHEMA_VERSION_V2
    assert validated_prep == prep

    # Trainer lineage validator accepts v2 and rejects v1 with input_preprocessing.
    train_bcs_ordinal._validate_checkpoint_lineage(ckpt_v2, path=Path("best.pt"))

    missing_prep = dict(ckpt_v2)
    missing_prep.pop("input_preprocessing")
    with pytest.raises(BCSCheckpointLoadError):
        _validate_checkpoint(missing_prep)

    bad_v1 = dict(ckpt_v2)
    bad_v1["checkpoint_schema_version"] = CHECKPOINT_SCHEMA_VERSION
    bad_v1["snapshot_schema"] = "bcs-category-snapshot-v1"
    with pytest.raises(BCSCheckpointLoadError):
        _validate_checkpoint(bad_v1)
    with pytest.raises(ValueError, match="must not declare input_preprocessing"):
        train_bcs_ordinal._validate_checkpoint_lineage(bad_v1, path=Path("best.pt"))

    # Mismatch between checkpoint and manifest input_preprocessing fails closed.
    bad_mismatch = json.loads(json.dumps({k: v for k, v in ckpt_v2.items() if k != "model_state_dict"}))
    bad_mismatch["model_state_dict"] = ckpt_v2["model_state_dict"]
    bad_mismatch["provenance"]["dataset_manifest"]["input_preprocessing"]["margin"] = 0.25
    with pytest.raises(BCSCheckpointLoadError, match="does not match dataset manifest"):
        _validate_checkpoint(bad_mismatch)


def test_serving_service_roi_crop_matches_precrop_tensor() -> None:
    torch.manual_seed(0)
    model = BCSOrdinalModel(pretrained=False).eval()
    prep = InputPreprocessing(mode=INPUT_MODE_ROI_BBOX, margin=0.10)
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
    )
    service = BCSInferenceService(loaded)

    # Create a distinctive two-tone image so ROI vs full-frame tensors differ markedly.
    img = Image.new("RGB", (200, 120), (0, 0, 255))
    for x in range(50, 150):
        for y in range(25, 95):
            img.putpixel((x, y), (255, 0, 0))
    buf = BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    # Without roi_bbox -> fail closed.
    with pytest.raises(BCSInferenceInputError, match="ROI bounding box is required"):
        service.infer(png_bytes)

    # With roi_bbox -> tensor must equal direct transform on the pre-cropped image.
    bbox = (50, 25, 150, 95)
    actual_tensor = service._prepare(png_bytes, roi_bbox=bbox)
    expected_crop, _ = crop_roi_image(img, bbox, margin=0.10)
    try:
        expected_tensor = build_transforms(64, train=False)(expected_crop).unsqueeze(0)
    finally:
        expected_crop.close()
    assert torch.allclose(actual_tensor, expected_tensor, atol=1e-6)
    result = service.infer(png_bytes, roi_bbox=bbox)
    assert result.bcs_category in BCS_CLASS_SCORES


def test_trainer_snapshot_v2_dataset_provenance_roundtrip(tmp_path: Path) -> None:
    dataset = _create_synthetic_dataset(tmp_path, include_ambiguous=True, per_class=10)
    data_root = tmp_path / "data"
    out_dir = data_root / "bcs-category-roi-v1"
    scan = scan_local_source(
        dataset, LOCAL_BCS_MAPPING, approved_roots=(data_root,), parse_roi_xml=True
    )
    split = create_category_split_plan(normalize_local_source_scan(scan), seed=42)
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
    provenance = train_bcs_ordinal._dataset_manifest_provenance(out_dir)
    assert provenance["schema_version"] == SNAPSHOT_SCHEMA_VERSION_V2
    assert provenance["input_preprocessing"] == prep.to_dict()
    lineage = train_bcs_ordinal._checkpoint_lineage(
        {"dataset_manifest": provenance, "config_sha256": "b" * 64}, "a" * 32
    )
    assert lineage["checkpoint_schema_version"] == CHECKPOINT_SCHEMA_VERSION_V2
    assert lineage["input_preprocessing"] == prep.to_dict()


# --- 4. API & Video Parity tests ---


class _FakeROIService:
    def __init__(self, category: int = 4) -> None:
        self.input_preprocessing = InputPreprocessing(mode=INPUT_MODE_ROI_BBOX, margin=0.10)
        self.calls: list[tuple[bytes, object]] = []
        self._category = category

    def infer(self, image_bytes: bytes, *, roi_bbox: object = None):
        self.calls.append((image_bytes, roi_bbox))
        return SimpleNamespace(bcs_category=self._category, lineage=None)


class _FakeDetector:
    def __init__(self, detections: list[Detection]) -> None:
        self.detections = detections
        self.received_sizes: list[tuple[int, int]] = []

    def detect(self, image_bytes: bytes):
        with Image.open(BytesIO(image_bytes)) as img:
            self.received_sizes.append(img.size)
            w, h = img.size
        return self.detections, w, h, 2.5


def _cow_detection(conf: float, box: tuple[int, int, int, int]) -> Detection:
    x1, y1, x2, y2 = box
    return Detection(
        class_name="cow",
        confidence=conf,
        bbox=APIBoundingBox(x_center=0.5, y_center=0.5, width=0.5, height=0.5),
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def _setup_roi_runtime(monkeypatch: pytest.MonkeyPatch, service: _FakeROIService) -> None:
    runtime = SimpleNamespace(
        package_id="test-roi-pkg",
        status=lambda: BCSRuntimeStatus(
            state="ready",
            model_status="experimental_not_approved",
            package_id="test-roi-pkg",
        ),
        get_service=lambda: service,
    )
    monkeypatch.setattr(api_main, "get_bcs_runtime", lambda: runtime)
    assert BCSRuntime is not None


def test_api_bcs_roi_runs_detector_and_uses_top_cow(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _FakeROIService(category=3)
    _setup_roi_runtime(monkeypatch, service)
    detector = _FakeDetector([
        _cow_detection(0.95, (10, 20, 110, 90)),
        _cow_detection(0.70, (50, 50, 150, 100)),
    ])
    monkeypatch.setattr(api_main, "get_detector", lambda: detector)

    img_bytes = _make_jpeg((200, 120))
    response = asyncio.run(api_main.evaluate_bcs(img_bytes))
    assert response.bcs_category == 3
    assert response.cow_detected is True
    assert detector.received_sizes == [(200, 120)]
    assert service.calls == [(img_bytes, (10, 20, 110, 90))]


def test_api_bcs_roi_returns_422_when_no_cow_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _FakeROIService(category=3)
    _setup_roi_runtime(monkeypatch, service)
    monkeypatch.setattr(api_main, "get_detector", lambda: _FakeDetector([]))

    with pytest.raises(api_main.HTTPException) as exc_info:
        asyncio.run(api_main.evaluate_bcs(_make_jpeg((200, 120))))
    assert exc_info.value.status_code == 422
    assert service.calls == []


def test_api_bcs_roi_aligns_exif_orientation_before_detector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _FakeROIService(category=2)
    _setup_roi_runtime(monkeypatch, service)
    detector = _FakeDetector([_cow_detection(0.9, (5, 10, 80, 120))])
    monkeypatch.setattr(api_main, "get_detector", lambda: detector)

    # Create a 160x100 JPEG tagged with EXIF Orientation=6 (90° CW -> 100x160 transposed).
    img = Image.new("RGB", (160, 100), (90, 90, 90))
    exif = Image.Exif()
    exif[274] = 6
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    exif_bytes = buf.getvalue()

    response = asyncio.run(api_main.evaluate_bcs(exif_bytes))
    assert response.bcs_category == 2
    assert detector.received_sizes == [(100, 160)]


def test_api_bcs_roi_explicit_bbox_skips_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _FakeROIService(category=5)
    _setup_roi_runtime(monkeypatch, service)

    def _fail_detector():
        pytest.fail("YOLO detector must not run when roi_bbox is supplied")

    monkeypatch.setattr(api_main, "get_detector", _fail_detector)
    img_bytes = _make_jpeg((200, 120))
    response = asyncio.run(api_main.evaluate_bcs(img_bytes, roi_bbox=(20, 10, 180, 110)))
    assert response.bcs_category == 5
    assert response.cow_detected is True
    assert service.calls == [(img_bytes, (20, 10, 180, 110))]


def test_video_coordinator_forwards_passage_bbox(tmp_path: Path) -> None:
    directory = tmp_path / "job1/result/tracking"
    target = directory / "passages/1"
    target.mkdir(parents=True)
    img_bytes = _make_jpeg((160, 100))
    (target / "best-original.jpg").write_bytes(img_bytes)
    summary = {
        "passage_evidence": {
            "status": "provisional_evidence_not_unique_animal_identity",
            "policy": {"calibration": "uncalibrated_confidence_proxy_not_visibility_or_bcs"},
            "intervals": [
                {
                    "sequence": 1,
                    "track_id": 7,
                    "status": "passage_evidence_candidate",
                    "start_frame": 0,
                    "end_frame": 10,
                    "start_timestamp_ms": 0.0,
                    "end_timestamp_ms": 100.0,
                    "end_exclusive": False,
                    "transition_method": "initial_confidence",
                    "warnings": [],
                    "candidate": {
                        "status": "available",
                        "track_id": 7,
                        "frame_index": 5,
                        "timestamp_ms": 50.0,
                        "original": "passages/1/best-original.jpg",
                        "bbox": [12, 18, 120, 88],
                        "bcs_eligibility": "not_assessed",
                        "bcs_status": "not_evaluated",
                    },
                }
            ],
            "unresolved_tracks": [],
            "warnings": [],
        }
    }
    (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    calls: list[tuple[bytes, object]] = []

    async def fake_evaluate(image, *, internal=False, roi_bbox=None):
        assert internal is True
        calls.append((image, roi_bbox))
        return SimpleNamespace(
            bcs_category=4,
            model_status="experimental_not_approved",
            package_id="fake-pkg",
            inference_time_ms=1.0,
            lineage=None,
        )

    async def run():
        coordinator = VideoBCSCoordinator(asyncio.get_running_loop(), fake_evaluate)
        try:
            await asyncio.to_thread(
                coordinator.finish_passages, tmp_path, "job1", threading.Event()
            )
        finally:
            await coordinator.close()

    asyncio.run(run())
    assert calls == [(img_bytes, (12, 18, 120, 88))]
