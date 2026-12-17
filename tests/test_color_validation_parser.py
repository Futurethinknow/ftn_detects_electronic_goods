"""Section 20 colour-validation helpers."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest
from PIL import Image

from ftn_detects_electronic_goods.color_validation import (
    apply_qwen_color_selection,
    build_color_candidates,
    hex_to_rgb,
    normalize_hex_color,
    parse_color_list,
    parse_qwen_color_response,
    process_colors_with_qwen,
)
from ftn_detects_electronic_goods.persistence import build_color_rows


def test_parse_qwen_color_response_accepts_fenced_json():
    raw = """```json
{"decisions": [
  {"id": "c1", "classification": "keep", "confidence": "High", "reason": "main body"},
  {"id": "C2", "classification": "SHADOW", "confidence": "high", "reason": "fold"}
]}
```"""
    decisions = parse_qwen_color_response(raw)
    assert set(decisions) == {"C1", "C2"}
    assert decisions["C1"]["classification"] == "KEEP"
    assert decisions["C1"]["confidence"] == "high"
    assert decisions["C2"]["classification"] == "SHADOW"


def test_parse_qwen_color_response_rejects_invalid():
    assert parse_qwen_color_response("") is None
    assert parse_qwen_color_response("not json") is None
    assert parse_qwen_color_response('{"decisions": [{"id": "X1", "classification": "KEEP", "confidence": "high"}]}') is None
    assert parse_qwen_color_response('{"decisions": [{"id": "C1", "classification": "MAYBE", "confidence": "high"}]}') is None
    dup = '{"decisions": [{"id": "C1", "classification": "KEEP", "confidence": "high"}, {"id": "C1", "classification": "KEEP", "confidence": "high"}]}'
    assert parse_qwen_color_response(dup) is None


def test_hex_helpers():
    assert normalize_hex_color("#ABCDEF") == "#abcdef"
    assert normalize_hex_color("abcdef") == "#abcdef"
    assert normalize_hex_color("#abc") == ""
    assert list(hex_to_rgb("#ff0000")) == [255.0, 0.0, 0.0]
    assert hex_to_rgb("zzz") is None


def test_parse_color_list_json_and_python_repr():
    assert parse_color_list('["#111111", "#222222"]') == ["#111111", "#222222"]
    assert parse_color_list("['#111111']") == ["#111111"]
    assert parse_color_list(None) == []
    assert parse_color_list(float("nan")) == []


def _row_with_colors():
    results = [
        {"type": "true_color", "name": "True Color", "gate": "True Color", "hex_raw": "#ff0000", "hex_final": "#ff0000", "proportion": 0.6},
        {"type": "true_color", "name": "True Color", "gate": "True Color", "hex_raw": "#800000", "hex_final": "#800000", "proportion": 0.4},
    ]
    return pd.Series(
        {
            "extracted_color_results": json.dumps(results),
            "extracted_raw_hexes": str(["#ff0000", "#800000"]),
            "extracted_hex_colors": str(["#ff0000", "#800000"]),
            "extracted_color_names": str(["True Color", "True Color"]),
            "extracted_color_result_types": str(["true_color", "true_color"]),
            "extracted_proportions": str([0.6, 0.4]),
            "extracted_lab_lch": "[]",
            "dominant_color_result_type": "true_color",
        }
    )


def test_build_candidates_and_apply_selection_removes_shadow():
    row = _row_with_colors()
    candidates = build_color_candidates(row)
    assert [c["candidate_id"] for c in candidates] == ["C1", "C2"]

    decisions = {
        "C1": {"id": "C1", "classification": "KEEP", "confidence": "high", "reason": "body"},
        "C2": {"id": "C2", "classification": "SHADOW", "confidence": "high", "reason": "fold"},
    }
    updates = apply_qwen_color_selection(row, candidates, kept_ids={"C1"}, decisions=decisions)

    assert updates["qwen_color_validation_kept_count"] == 1
    assert updates["qwen_color_validation_removed_count"] == 1
    kept = parse_color_list(updates["extracted_color_results"])
    assert len(kept) == 1 and kept[0]["hex_final"] == "#ff0000"
    assert abs(float(kept[0]["proportion"]) - 1.0) < 1e-6  # renormalised
    removed = parse_color_list(updates["qwen_color_validation_removed_colors"])
    assert removed[0]["hex_final"] == "#800000"


def test_apply_selection_with_unparseable_decisions_is_incomplete():
    """A None / inconsistent decision set marks the row incomplete and touches no colour column."""
    row = _row_with_colors()
    candidates = build_color_candidates(row)
    updates = apply_qwen_color_selection(row, candidates, kept_ids=None, decisions=None)
    assert updates["qwen_color_validation_status"] == "incomplete_response"
    assert updates["qwen_color_validation_kept_count"] == 0
    assert updates["qwen_color_validation_removed_count"] == 0
    assert "extracted_color_results" not in updates  # original colours preserved


@pytest.mark.parametrize(("optical_type", "first_classification"), [("opaque", "KEEP"), ("transparent", "EMISSION")])
def test_colab_validation_removes_emission_and_preserves_color_identity(tmp_path, optical_type, first_classification):
    source, mask, cutout = (tmp_path / name for name in ("source.png", "mask.png", "cutout.png"))
    with Image.new("RGB", (32, 32), "#ff0000") as image:
        image.paste("#800000", (16, 0, 32, 32))
        image.save(source)
        with image.convert("RGBA") as rgba:
            rgba.save(cutout)
    with Image.new("L", (32, 32), 255) as image:
        image.save(mask)

    row = _row_with_colors().to_dict()
    colors = json.loads(row["extracted_color_results"])
    colors[1]["identity_hex"] = "#810100"
    row.update(
        image_path=str(source), mask_path=str(mask), cutout_path=str(cutout), color_reference_path=str(cutout),
        item_name="monitor", qwen_label="monitor", qwen_optical_type=optical_type, extracted_color_results=json.dumps(colors),
    )

    def generate(images, prompts, *, schema, **kwargs):
        assert len(images[0]) == 2 and "EMISSION:" in prompts[0]
        assert "EMISSION" in schema["properties"]["decisions"]["items"]["properties"]["classification"]["enum"]
        return [{"text": json.dumps({"decisions": [
            {"id": "C1", "reason": "main body or display", "classification": first_classification},
            {"id": "C2", "reason": "screen light", "classification": "EMISSION"},
        ]})}]

    qwen = SimpleNamespace(model=True, generate_batch=generate)
    result = process_colors_with_qwen(pd.DataFrame([row]), qwen, source_pixel_limits=(224**2, 448**2)).iloc[0]
    assert result["qwen_color_validation_status"] == "ok"
    assert json.loads(result["extracted_hex_colors"]) == (["#ff0000"] if first_classification == "KEEP" else [])
    swatches = {swatch["candidate_id"]: swatch for swatch in build_color_rows(result)}
    assert swatches["C1"]["removed"] == (first_classification == "EMISSION")
    assert swatches["C2"]["removed"] and swatches["C2"]["validation_classification"] == "EMISSION"
    assert swatches["C2"]["identity_hex"] == "#810100"
