"""Shared ROI geometry, preprocessing contract, and Pascal VOC XML parsing for BCS."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any
import xml.etree.ElementTree as ET

from PIL import Image

INPUT_MODE_FULL_FRAME = "full_frame"
INPUT_MODE_ROI_BBOX = "roi_bbox"
VALID_INPUT_MODES = frozenset({INPUT_MODE_FULL_FRAME, INPUT_MODE_ROI_BBOX})

DEFAULT_ROI_MARGIN = 0.10
MIN_ROI_MARGIN = 0.0
MAX_ROI_MARGIN = 0.50
DUPLICATE_BOX_IOU_THRESHOLD = 0.80

BBOX_SOURCE_XML_SIDECAR = "xml_sidecar"
EXCLUSION_CROSS_CATEGORY = "cross_category_identical_digest"
EXCLUSION_AMBIGUOUS_ROI = "ambiguous_multiple_roi"
VALID_EXCLUSION_REASONS_V2 = frozenset({EXCLUSION_CROSS_CATEGORY, EXCLUSION_AMBIGUOUS_ROI})

_FORBIDDEN_XML_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_PREPROCESSING_KEYS_FULL = frozenset({"mode", "margin", "bbox_source"})
_PREPROCESSING_KEYS_MIN = frozenset({"mode", "margin"})
_DICT_BBOX_KEYS = frozenset({"x1", "y1", "x2", "y2"})


class ROIError(ValueError):
    """Base error for invalid ROI geometry or preprocessing metadata."""


class ROIParseError(ROIError):
    """Raised when a Pascal VOC XML annotation is malformed or inconsistent."""


class ROIAmbiguousError(ROIError):
    """Raised when multiple non-duplicate bounding boxes appear in one XML."""


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def _to_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ROIError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ROIError(f"{name} must be finite")
    return result


def _validate_margin(margin: object) -> float:
    value = _to_finite_float(margin, "ROI margin")
    if not MIN_ROI_MARGIN <= value <= MAX_ROI_MARGIN:
        raise ROIError(
            f"ROI margin must be between {MIN_ROI_MARGIN} and {MAX_ROI_MARGIN}"
        )
    return value


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Absolute pixel bounding box with exclusive (x2, y2) upper bounds."""

    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        if any(not _is_strict_int(v) for v in (self.x1, self.y1, self.x2, self.y2)):
            raise ROIError("bounding box coordinates must be integers")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ROIError("bounding box must have positive width and height")

    def to_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]

    def to_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass(frozen=True, slots=True)
class InputPreprocessing:
    """Immutable preprocessing contract shared across snapshot, training, and serving."""

    mode: str
    margin: float = 0.0
    bbox_source: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in VALID_INPUT_MODES:
            raise ROIError(f"unsupported BCS input mode: {self.mode!r}")
        margin = _validate_margin(self.margin)
        if self.mode == INPUT_MODE_FULL_FRAME:
            if margin != 0.0 or self.bbox_source is not None:
                raise ROIError("full_frame preprocessing must have margin=0.0 and bbox_source=None")
        elif self.bbox_source is not None and self.bbox_source != BBOX_SOURCE_XML_SIDECAR:
            raise ROIError(f"unsupported ROI bbox_source: {self.bbox_source!r}")
        object.__setattr__(self, "margin", margin)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "margin": self.margin,
            "bbox_source": self.bbox_source,
        }


FULL_FRAME_PREPROCESSING = InputPreprocessing(
    mode=INPUT_MODE_FULL_FRAME,
    margin=0.0,
    bbox_source=None,
)


def validate_input_preprocessing(
    raw: Mapping[str, Any] | InputPreprocessing | None,
) -> InputPreprocessing:
    """Validate and normalize an input preprocessing specification."""
    if raw is None:
        return FULL_FRAME_PREPROCESSING
    if isinstance(raw, InputPreprocessing):
        return InputPreprocessing(
            mode=raw.mode,
            margin=raw.margin,
            bbox_source=raw.bbox_source,
        )
    if not isinstance(raw, Mapping):
        raise ROIError("input_preprocessing must be a mapping")
    keys = frozenset(raw.keys())
    if keys not in {_PREPROCESSING_KEYS_FULL, _PREPROCESSING_KEYS_MIN}:
        raise ROIError("input_preprocessing has invalid fields")
    mode = raw["mode"]
    if type(mode) is not str:
        raise ROIError("input_preprocessing mode must be a string")
    margin = raw["margin"]
    bbox_source = raw.get("bbox_source")
    if bbox_source is not None and type(bbox_source) is not str:
        raise ROIError("input_preprocessing bbox_source must be a string or null")
    return InputPreprocessing(mode=mode, margin=margin, bbox_source=bbox_source)


def coerce_bbox(
    raw: BoundingBox | Sequence[float] | Mapping[str, Any],
) -> tuple[float, float, float, float]:
    """Coerce a BoundingBox, 4-sequence, or {x1,y1,x2,y2} mapping into finite floats."""
    if isinstance(raw, BoundingBox):
        return (float(raw.x1), float(raw.y1), float(raw.x2), float(raw.y2))
    if isinstance(raw, Mapping):
        if frozenset(raw.keys()) != _DICT_BBOX_KEYS:
            raise ROIError("bounding box mapping must contain exactly x1, y1, x2, y2")
        coords = (raw["x1"], raw["y1"], raw["x2"], raw["y2"])
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        if len(raw) != 4:
            raise ROIError("bounding box sequence must have exactly four coordinates")
        coords = (raw[0], raw[1], raw[2], raw[3])
    else:
        raise ROIError("bounding box must be a BoundingBox, 4-sequence, or mapping")
    x1, y1, x2, y2 = (
        _to_finite_float(coords[0], "x1"),
        _to_finite_float(coords[1], "y1"),
        _to_finite_float(coords[2], "x2"),
        _to_finite_float(coords[3], "y2"),
    )
    if x2 <= x1 or y2 <= y1:
        raise ROIError("bounding box must have x2 > x1 and y2 > y1")
    return (x1, y1, x2, y2)


def box_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Compute intersection-over-union for two pixel bounding boxes."""
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    union = area_a + area_b - inter_area
    return float(inter_area) / float(union) if union > 0 else 0.0


def clamp_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
) -> BoundingBox:
    """Clamp a bounding box to image bounds [0, width] x [0, height]."""
    if not _is_strict_int(width) or not _is_strict_int(height) or width <= 0 or height <= 0:
        raise ROIError("image dimensions must be positive integers")
    fx1 = _to_finite_float(x1, "x1")
    fy1 = _to_finite_float(y1, "y1")
    fx2 = _to_finite_float(x2, "x2")
    fy2 = _to_finite_float(y2, "y2")
    if fx2 <= fx1 or fy2 <= fy1:
        raise ROIError("bounding box must have x2 > x1 and y2 > y1")
    cx1 = max(0, min(width, int(math.floor(fx1))))
    cy1 = max(0, min(height, int(math.floor(fy1))))
    cx2 = max(0, min(width, int(math.ceil(fx2))))
    cy2 = max(0, min(height, int(math.ceil(fy2))))
    if cx2 <= cx1 or cy2 <= cy1:
        raise ROIError("clamped bounding box is empty")
    return BoundingBox(cx1, cy1, cx2, cy2)


def expand_bbox(
    bbox: BoundingBox,
    width: int,
    height: int,
    margin: float,
) -> BoundingBox:
    """Expand a bounding box by a relative margin on each side and clamp to image bounds."""
    validated_margin = _validate_margin(margin)
    bw = bbox.x2 - bbox.x1
    bh = bbox.y2 - bbox.y1
    pad_x = bw * validated_margin
    pad_y = bh * validated_margin
    return clamp_bbox(
        bbox.x1 - pad_x,
        bbox.y1 - pad_y,
        bbox.x2 + pad_x,
        bbox.y2 + pad_y,
        width,
        height,
    )


def crop_roi_image(
    image: Image.Image,
    bbox: BoundingBox | Sequence[float] | Mapping[str, Any],
    *,
    margin: float = DEFAULT_ROI_MARGIN,
) -> tuple[Image.Image, BoundingBox]:
    """Crop an image to a clamped, margin-expanded ROI bounding box."""
    width, height = image.size
    fx1, fy1, fx2, fy2 = coerce_bbox(bbox)
    clamped = clamp_bbox(fx1, fy1, fx2, fy2, width, height)
    expanded = expand_bbox(clamped, width, height, margin)
    return image.crop(expanded.to_tuple()), expanded


def _parse_int_tag(parent: ET.Element, tag: str) -> int:
    text = parent.findtext(tag)
    if text is None:
        raise ROIParseError(f"missing XML tag <{tag}>")
    stripped = text.strip()
    if not stripped:
        raise ROIParseError(f"empty XML tag <{tag}>")
    try:
        return int(stripped)
    except ValueError:
        raise ROIParseError(f"invalid integer in XML tag <{tag}>") from None


def _parse_float_tag(parent: ET.Element, tag: str) -> float:
    text = parent.findtext(tag)
    if text is None:
        raise ROIParseError(f"missing XML tag <{tag}>")
    stripped = text.strip()
    if not stripped:
        raise ROIParseError(f"empty XML tag <{tag}>")
    try:
        value = float(stripped)
    except ValueError:
        raise ROIParseError(f"invalid number in XML tag <{tag}>") from None
    if not math.isfinite(value):
        raise ROIParseError(f"non-finite number in XML tag <{tag}>")
    return value


def parse_pascal_voc_roi(
    xml_bytes: bytes,
    *,
    expected_label: str | None = None,
    image_size: tuple[int, int] | None = None,
    duplicate_iou_threshold: float = DUPLICATE_BOX_IOU_THRESHOLD,
) -> BoundingBox:
    """Parse one clamped ROI bounding box from a Pascal VOC XML annotation.

    Near-duplicate boxes whose pairwise IoU all meet duplicate_iou_threshold are
    merged into their enclosing union. Disjoint or ambiguous multi-box XMLs raise
    ROIAmbiguousError.
    """
    if not isinstance(xml_bytes, (bytes, bytearray, memoryview)):
        raise ROIParseError("XML annotation input must be bytes")
    payload = bytes(xml_bytes)
    if not payload or _FORBIDDEN_XML_RE.search(payload):
        raise ROIParseError("XML annotation is empty or contains forbidden declarations")
    threshold = _to_finite_float(duplicate_iou_threshold, "duplicate_iou_threshold")
    if not 0.0 < threshold <= 1.0:
        raise ROIParseError("duplicate_iou_threshold must be in (0, 1]")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        raise ROIParseError("XML annotation could not be parsed") from None

    if image_size is not None:
        width, height = image_size
        if not _is_strict_int(width) or not _is_strict_int(height) or width <= 0 or height <= 0:
            raise ROIParseError("image_size must contain positive integers")
    else:
        size_elem = root.find("size")
        if size_elem is None:
            raise ROIParseError("missing XML <size> element")
        width = _parse_int_tag(size_elem, "width")
        height = _parse_int_tag(size_elem, "height")
        if width <= 0 or height <= 0:
            raise ROIParseError("XML <size> dimensions must be positive")

    objects = root.findall("object")
    if not objects:
        raise ROIParseError("XML annotation contains no <object> elements")

    boxes: list[BoundingBox] = []
    for obj in objects:
        name = (obj.findtext("name") or "").strip()
        if not name:
            raise ROIParseError("XML <object> is missing <name>")
        if expected_label is not None and name != expected_label:
            raise ROIParseError("XML <object> label does not match folder category")
        bndbox = obj.find("bndbox")
        if bndbox is None:
            raise ROIParseError("XML <object> is missing <bndbox>")
        xmin = _parse_float_tag(bndbox, "xmin")
        ymin = _parse_float_tag(bndbox, "ymin")
        xmax = _parse_float_tag(bndbox, "xmax")
        ymax = _parse_float_tag(bndbox, "ymax")
        try:
            boxes.append(clamp_bbox(xmin, ymin, xmax, ymax, width, height))
        except ROIError as error:
            raise ROIParseError(str(error)) from None

    if len(boxes) == 1:
        return boxes[0]

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if box_iou(boxes[i], boxes[j]) < threshold:
                raise ROIAmbiguousError(
                    "XML annotation contains multiple non-duplicate bounding boxes"
                )
    return BoundingBox(
        x1=min(box.x1 for box in boxes),
        y1=min(box.y1 for box in boxes),
        x2=max(box.x2 for box in boxes),
        y2=max(box.y2 for box in boxes),
    )
