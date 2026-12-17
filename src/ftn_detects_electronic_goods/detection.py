"""Qwen electronic goods detection on complete source images."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd
from tqdm import tqdm

from .config import ELECTRONIC_GOODS_GROUPS, IMAGE_COLUMNS, ITEM_COLUMNS, ElectronicGoodsConfig
from .qwen import GenerationResult, QwenVL, confidence_from_text_span, generate_batch_with_fallback
from .utils import safe_stem, load_rgb_image

DETECTION_FIELDS = ("electronic_goods_group", "item_name", "simple_name")
DETECTION_SCHEMA = {
    "type": "array",
    "items": {
        "type": "array",
        "prefixItems": [
            {"type": "string", "enum": ELECTRONIC_GOODS_GROUPS},
            {"type": "string", "minLength": 1},
            {"type": "string", "minLength": 1},
        ],
        "minItems": len(DETECTION_FIELDS), "maxItems": len(DETECTION_FIELDS), "items": False,
    },
}
DETECTION_EXAMPLE = json.dumps([
    ["electronic goods", "silver laptop", "laptop"],
    ["electronic goods", "black computer mouse", "computer mouse"],
    ["electronic goods", "over-ear headphones", "headphones"],
], separators=(",", ":"))


ITEMS_PROMPT = f"""
<Task>
Identify clearly visible electronic devices, computer peripherals, and technology accessories, including smartphones, laptops, tablets, monitors, televisions, keyboards, mice, headphones, speakers, cameras, gaming devices, wearables, chargers, and cables.
</Task>

<Rules>
  <Categories>
  Assign exactly one category from: {", ".join(ELECTRONIC_GOODS_GROUPS)}.
  - electronic goods: smartphones, laptops, desktop computers, tablets, e-readers, monitors, televisions, keyboards, mice, webcams, microphones, headphones, earbuds, speakers, cameras, camera lenses, gaming consoles, game controllers, VR headsets, smartwatches, fitness trackers, routers, printers, projectors, external drives, chargers, power banks, cables, adapters, docking stations, and dedicated device cases or stands.
  - Include these products even when switched off, connected to another device, mounted, or worn.
  - Exclude furniture, unrelated household objects, decorative items, ordinary clothing, empty packaging, and unrelated mechanical equipment.
  Classify by the main visually supported function.
  </Categories>

  <Eligibility>
  - Require visible evidence of the physical product's identity and electronic or technology-related design or function.
  - Placement on a desk or near another electronic device alone is insufficient.
  - Include dedicated technology accessories when distinctive visible features establish their identity, even if they are not powered.
  - Exclude people, real animals, reflections, and printed or screen depictions. A physical display device is eligible; objects depicted on its screen are not.
  - Partial occlusion is acceptable when distinctive visible features establish identity. Omit unrecognizable objects.
  </Eligibility>

  <Naming>
  - item_name: a short, singular lowercase English noun phrase naming the visible physical product. Use conventional product names such as "headphones" or "earbuds" when appropriate.
  - Name the visible product, not displayed content, inferred hidden contents, or hidden internal components.
  - simple_name: a short segmentation prompt for the SAME product. Preserve essential compounds such as "wireless mouse", "game controller", "charging cable", "power bank", and "docking station".
  - Repeat item_name when removing qualifiers would change or obscure identity.
  - Never use generic names such as "object", "item", "product", or "accessory".
  - Return each object type once, regardless of instance count, color, size, brand, or viewpoint.
  </Naming>
</Rules>

<Output_Format>
Return a JSON array of rows. Each row contains exactly three strings in this order:
{json.dumps(DETECTION_FIELDS)}
Return [] when no objects qualify.
Example: {DETECTION_EXAMPLE}
</Output_Format>
""".strip()


# ── Parsing ──────────────────────────────────────────────────────────────────
def locate_json_string(
    text: str,
    value: str,
    search_start: int,
) -> tuple[Optional[tuple[int, int]], int]:
    literal = json.dumps(
        str(value),
        ensure_ascii=False,
    )
    literal_start = text.find(
        literal,
        search_start,
    )

    if literal_start < 0:
        return None, search_start

    literal_end = (
        literal_start
        + len(literal)
    )
    value_start = literal_start + 1
    value_end = literal_end - 1
    return (
        (value_start, value_end),
        literal_end,
    )


def parse_electronic_goods_items_output(generation_result: GenerationResult) -> list[dict[str, Any]]:
    if not isinstance(generation_result, dict):
        raise ValueError("Invalid Qwen generation result")
    if generation_result.get("error"):
        raise ValueError(generation_result["error"])
    text = generation_result.get("text", "")
    token_details = generation_result.get("token_details", [])
    try:
        payload = json.loads(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid detection JSON: {error}") from error
    if not isinstance(payload, list):
        raise ValueError("Detection output must be an array of rows")

    invalid_names = {"", "-", "unknown", "object", "item", "product", "accessory", "component", "surface", *ELECTRONIC_GOODS_GROUPS}
    detections, search_cursor = {}, 0
    for row in payload:
        if not isinstance(row, list) or len(row) != len(DETECTION_FIELDS) or not all(isinstance(value, str) and value.strip() for value in row):
            raise ValueError("Each detection must contain exactly three nonempty strings")
        group, raw_name, raw_simple_name = row
        group_span, search_cursor = locate_json_string(text, group, search_cursor)
        item_span, search_cursor = locate_json_string(text, raw_name, search_cursor)
        _, search_cursor = locate_json_string(text, raw_simple_name, search_cursor)
        if group not in ELECTRONIC_GOODS_GROUPS:
            raise ValueError(f"Unsupported electronic goods group: {group}")
        name = re.sub(r"\s+", " ", raw_name.casefold().replace("_", " ")).strip()
        simple_name = re.sub(r"\s+", " ", raw_simple_name.casefold().replace("_", " ")).strip()
        if name in invalid_names:
            raise ValueError(f"Invalid item name: {name}")
        detection = {
            "electronic_goods_group": group, "item_name": name,
            "simple_name": name if simple_name in invalid_names else simple_name,
            "electronic_goods_group_confidence": confidence_from_text_span(token_details, *(group_span or (None, None))),
            "item_confidence": confidence_from_text_span(token_details, *(item_span or (None, None))),
        }
        existing = detections.get(name)
        if existing is None or detection["item_confidence"] > existing["item_confidence"]:
            detections[name] = detection
    return [{"local_item_id": index, **item} for index, item in enumerate(detections.values(), 1)]

# ── Inference ────────────────────────────────────────────────────────────────

def run_qwen_detection(qwen: QwenVL, image_paths: Sequence[Path], cfg: ElectronicGoodsConfig) -> dict[str, GenerationResult]:
    outputs = {}
    for start in tqdm(range(0, len(image_paths), cfg.qwen_batch_size), desc="Qwen electronic goods detection"):
        paths, images = [], []
        for path in image_paths[start:start + cfg.qwen_batch_size]:
            resolved = str(Path(path).resolve())
            try:
                images.append(load_rgb_image(path))
                paths.append(resolved)
            except Exception as error:
                outputs[resolved] = {"text": "", "token_details": [], "error": f"Image preparation failed: {type(error).__name__}: {error}"}
        try:
            results = generate_batch_with_fallback(
                qwen, images, [ITEMS_PROMPT] * len(images), max_new_tokens=cfg.qwen_detection_max_new_tokens,
                schema=DETECTION_SCHEMA, pixel_limits=(256 * 32 * 32, 1280 * 32 * 32),
            )
            outputs.update(zip(paths, results))
        finally:
            for image in images: image.close()
    return outputs

def detect_electronic_goods_items(qwen: QwenVL, image_paths: Sequence[Path], cfg: ElectronicGoodsConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    outputs = run_qwen_detection(qwen, image_paths, cfg)
    items, images = [], []
    for image_index, path in enumerate(image_paths, 1):
        path = str(Path(path).resolve())
        generation = outputs.get(path, {"text": "", "error": "Missing Qwen detection result"})
        error = ""
        try:
            detections = parse_electronic_goods_items_output(generation)
            status = "ok" if detections else "no_electronic_goods_items"
        except ValueError as failure:
            detections, status, error = [], "qwen_detection_error", str(failure)
        image_key = f"{safe_stem(path)}_{image_index:05d}"
        for number, detection in enumerate(detections, 1):
            row = dict.fromkeys(ITEM_COLUMNS)
            row.update({key: value for key, value in detection.items() if key in ITEM_COLUMNS})
            row.update(image_name=Path(path).name, image_path=path, object_id=f"{image_key}_object_{number:03d}", object_number=number, sam_status="pending", sam_duplicate_of="", sam_instance_count=0, mask_area_pixels=0, sam_boxes_xyxy_px="", mask_path="", cutout_path="", overlay_path="")
            items.append(row)
        images.append({"image_name": Path(path).name, "image_path": path, "status": status, "objects_detected": len(detections), "qwen_detection_raw": generation.get("text", ""), "qwen_detection_error": error, "sam_objects_segmented": 0, "sam_duplicates_removed": 0})
    return pd.DataFrame(items, columns=ITEM_COLUMNS), pd.DataFrame(images, columns=IMAGE_COLUMNS)
