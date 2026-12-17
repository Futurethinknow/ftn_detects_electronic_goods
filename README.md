# ftn_detects_electronic_goods

Electronic goods image pipeline based on the `electronic_goods_qwen_11_12.py` Colab export.

1. Qwen3-VL detects visible electronic devices, computer peripherals and dedicated technology accessories.
2. SAM3 segments every instance, merges contained masks with the same label, and suppresses duplicate masks across labels at 0.80 IoU.
3. Qwen3-VL analyzes the marked source scene and an unaltered target crop, returning the notebook's 15 attributes and their token confidences.
4. Optional color stages extract swatches and validate them using spatial evidence to discard artifacts, including colors from screens or LEDs. The worker persists color identities and catalog matches using CAM16.
5. Local runs write CSVs, cutouts and a static HTML gallery.

Two ways to run it:

- **run mode** (default): a local folder of images → CSVs, cutouts and HTML
  reports under one output folder. No database, no S3.
- **worker mode**: claims electronic goods source rows from
  `detections.electronic_goods_work_queue`, downloads them from the electronic goods source bucket, runs
  the same stages and writes to `detections.electronic_goods_*` (see _Database sink_).

## Pipeline

```
input_images/*.jpg
 │
 ├─ detect      Qwen3-VL electronic goods types (batch 8)
 │                                                    → object_detections.csv, image_results.csv
 ├─ segment     SAM3 text prompts, every instance, global IoU threshold 0.80
 │                                                    → sam3_item_results.csv
 │                                                    → masks/, masked_cutouts/, annotated_images/
 ├─ attributes  Qwen3-VL on the marked scene and original target crop
 │                                                    → electronic_goods_items.csv, final_results.csv
 ├─ colors      swatch extraction                  → final_results_with_color.csv
 ├─ validate    spatial swatch validation          → final_results_with_validated_color.csv
 └─ report                                            → reports/detections.html
```

Models: `Qwen/Qwen3-VL-8B-Instruct` (bf16 on CUDA, `device_map="auto"`) and
the SAM3 image model from `facebookresearch/sam3` with a local `sam3.pt`
checkpoint.

## Install

Use Python 3.12 or newer. The Docker image matches the notebook
with PyTorch 2.10.0 and CUDA 12.8.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # torch, transformers, qwen-vl-utils, opencv, scipy, sklearn …
./scripts/install_sam3.sh        # clones facebookresearch/sam3 into third_party/ and pip-installs it
cp .env.example .env             # set HF_TOKEN and the paths
```

Put the SAM3 checkpoint at `models/sam3/sam3.pt` (or point
`ELECTRONIC_GOODS_SAM3_CHECKPOINT` / `--sam3-checkpoint` at it). The notebook installed
`transformers` from git main; a release ≥ 4.57 ships `Qwen3VLForConditionalGeneration`.

A GPU with roughly 24 GB is comfortable for the 8B Qwen model in bf16 plus
SAM3. Everything runs on CPU too, only very slowly.

## Run

```bash
# full run over a folder
ftn_detects_electronic_goods --input-dir ./data/input_images --output-dir ./data/output

# full notebook stages including color extraction and validation
ftn_detects_electronic_goods --input-dir ./data/input_images --output-dir ./data/output --with-validation

# first 20 images, no colour validation, keep an existing output folder
ftn_detects_electronic_goods --input-dir ./data/input_images --max-images 20 --skip-validation --no-reset

# resume from the CSVs of an earlier run
ftn_detects_electronic_goods --output-dir ./data/output --from-stage colors
ftn_detects_electronic_goods --output-dir ./data/output --from-stage report

# show the resolved configuration
ftn_detects_electronic_goods --print-config
```

`python -m ftn_detects_electronic_goods …` works the same way. Stages are
`detect segment attributes colors validate report`; each one reads its
input CSV from the output folder when it is not already in memory, so any
contiguous range can be re-run with `--from-stage` / `--to-stage`.

With the built-in defaults, local runs finish with the detection gallery. Use
`--with-colors` for extraction or `--with-validation` for both color stages.
The sample environment enables both stages. Use `--to-stage attributes` to stop
before color processing and reports.

`--from-stage segment` always reads `object_detections.csv`, avoiding repeated
instance expansion. Attribute results are checkpointed after each generated batch.
`--from-stage report` reads the CSVs without loading models.

`qwen_pattern` stores the broad pattern family, and `qwen_pattern_type` stores
the specific design, following the notebook prompt. The detection and attribute
stages retry failed batches per image and preserve individual errors.

Configuration precedence: defaults → `.env` → `ELECTRONIC_GOODS_*` environment
variables → CLI flags. The sample `.env.example` uses local Qwen. For a hosted
model, set `ELECTRONIC_GOODS_QWEN_BACKEND=openai` and `ELECTRONIC_GOODS_QWEN_API_BASE`.

## Outputs

| File                                     | Contents                                                                                                    |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `object_detections.csv`                  | electronic product types, `electronic_goods_group` (`electronic goods`), group confidence and `simple_name` fallback |
| `sam3_item_results.csv`                  | every instance and failure, including `duplicate_suppressed` rows and `sam_duplicate_of`                    |
| `electronic_goods_items.csv`             | successful cutouts enriched with the 15 attributes, their confidences and `legacy_name`                     |
| `final_results.csv`                      | latest results from the last completed enrichment stage                                                     |
| `final_results_with_color.csv`           | extracted swatches before validation                                                                        |
| `final_results_with_validated_color.csv` | validated swatches and candidate decisions                                                                  |
| `image_results.csv`                      | per-image detection status, raw response and segmented / duplicate counts                                   |
| `reports/detections.html`                | source-image previews and electronic goods item cards                                                       |
| `reports/color_review.html`              | optional report when extracted color results are available                                                  |

## Database sink (worker mode)

Results use the independent `detections.electronic_goods_*` tables.
Set `ELECTRONIC_GOODS_SOURCE_TABLE` to the schema-qualified source table or view exposing
`id` and `save_image`. Use `--image-ids` or `--limit` to select source rows.

| Table                                    | Contents                                                               |
| ---------------------------------------- | ---------------------------------------------------------------------- |
| `detections.electronic_goods_work_queue` | image leases (`claimed_by`, `claimed_at`)                              |
| `detections.electronic_goods_processed`  | per-image status, counts and raw Qwen detection response               |
| `detections.electronic_goods_items`      | electronic goods instances, segmentation audit, attributes and S3 keys |
| `detections.electronic_goods_colors`     | optional extracted and validated swatches                              |

The worker expects the four base tables listed below. Provision them before
applying the color migration. The writers in `persistence.py` define the item
and swatch columns through `_ITEM_COLUMNS` and `_COLOR_COLUMNS`.

For parity runs, set `ELECTRONIC_GOODS_COLOR_VALIDATION=true` and
`ELECTRONIC_GOODS_COLOR_VALIDATOR=qwen`. The separate validation worker uses the
original image, mask and stored color reference when the item has a color
reference key. Reprocess historical items from their source images to generate
that evidence. Historical rows without the reference key use crop-only validation.

To rematch saved swatches from their stored raw or explicit identity colors:

```sh
python scripts/backfill_color_identity.py --dry-run
python scripts/backfill_color_identity.py
```

| Table                         | Columns and constraints the code relies on                                                                                                                                                                                                      |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `electronic_goods_work_queue` | `image_id` PK, `enqueued_at`, `claimed_by`, `claimed_at`, `attempts int NOT NULL DEFAULT 0`, `last_error text`                                                                                                                                  |
| `electronic_goods_processed`  | `image_id` UNIQUE (`ON CONFLICT (image_id)`), `status` (`ok`, `image_error`, `failed`), `error`, `objects_detected`, `sam_objects_segmented`, `sam_duplicates_removed`, `qwen_detection_raw`, `pipeline_version`, `worker_name`, `processed_at` |
| `electronic_goods_items`      | `id` serial PK (returned on insert), every column in `_ITEM_COLUMNS`, plus `color_validation_claimed_by`, `color_validation_claimed_at` and `color_validation_attempts int NOT NULL DEFAULT 0` for the validation backfill                      |
| `electronic_goods_colors`     | every column in `_COLOR_COLUMNS`; UNIQUE `(detection_id, swatch_index)`, `detection_id` → `electronic_goods_items.id`                                                                                                                           |

`sam_boxes_xyxy_px` and `color_validation_decisions` are `jsonb`.

Every claim counts as an attempt. An image that fails `ELECTRONIC_GOODS_MAX_ATTEMPTS`
times (default 3) is written to `electronic_goods_processed` with status `failed` and the
last error, and leaves the queue; a validation item gets
`color_validation_status = 'failed'`. To retry them, delete those
`electronic_goods_processed` rows and re-queue, or reset `color_validation_status` and
`color_validation_attempts`. Existing tables need the attempt columns first:

```sql
ALTER TABLE detections.electronic_goods_work_queue
    ADD COLUMN IF NOT EXISTS attempts integer NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS last_error text;
ALTER TABLE detections.electronic_goods_items
    ADD COLUMN IF NOT EXISTS color_validation_attempts integer NOT NULL DEFAULT 0;
```

Configure the source table, buckets, database connection and grants for the
deployment. The unit tests use synthetic data.

Generated files go to `ELECTRONIC_GOODS_S3_OUTPUT_BUCKET` under
`ELECTRONIC_GOODS_S3_OUTPUT_PREFIX/<image_id>/{cutouts,masks,overlays,evidence}/`;
crops and evidence tiles are on by default, masks and overlays off.

```bash
# enqueue up to 20 images (skips images already in detections.electronic_goods_processed)
ftn_detects_electronic_goods --mode queue --limit 20
# enqueue selected electronic goods images
ftn_detects_electronic_goods --mode queue --image-ids 10 20

# run a worker (needs DATABASE_URL, AWS creds, the SAM3 checkpoint)
ftn_detects_electronic_goods --mode worker --batch-size 8 --continuous

# queue / processed counts
ftn_detects_electronic_goods --mode stats
```

The worker keeps one Qwen and one SAM3 instance loaded, processes each claimed
batch through the notebook stages in a scratch folder under
`ELECTRONIC_GOODS_OUTPUT_DIR/batches/`, persists each image in its own transaction,
removes finished images from the queue and releases failed ones. Stale leases
older than `ELECTRONIC_GOODS_CLAIM_TIMEOUT_MINUTES` are released by whichever worker
takes the advisory lock. `Dockerfile` + `entrypoint.sh` build a CUDA worker
image; mount `sam3.pt` at `/opt/models/sam3/sam3.pt`.

Without Docker, `deploy/electronic-goods-worker@.service` is a systemd user unit; `%i`
is the mode. It expects the checkout at `~/ftn_detects_electronic_goods` with its
`.venv` (see Install) and the environment in `~/.config/ftn-detects-electronic-goods.env`,
so the relative `ELECTRONIC_GOODS_SAM3_*` paths resolve from the checkout.

```bash
cp deploy/electronic-goods-worker@.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now electronic-goods-worker@worker.service electronic-goods-worker@validate.service
```

Both workers renew their leases while a batch runs, so only a crashed worker's
claims wait for `ELECTRONIC_GOODS_CLAIM_TIMEOUT_MINUTES`.

## Layout

```
src/ftn_detects_electronic_goods/
  config.py              ElectronicGoodsConfig (env + CLI), column schemas
  qwen.py                QwenVL: load + batched greedy generate
  detection.py           electronic goods detection prompt, detection array parser and source-image inference
  sam3_segmentation.py   Sam3Runner, every instance, duplicate suppression and RGBA cutouts
  electronic_goods_attributes.py  15-value attribute parser, confidences and legacy labels
  color_extraction.py    swatch extraction with CAM16 histogram routing
  color_validation.py    spatial validation using the original scene and color reference
  report.py              static HTML gallery and color review
  pipeline.py            stage runner with CSV resume
  db.py, s3.py           connection pool, source downloads and asset uploads
  persistence.py         DataFrames → detections.electronic_goods_* rows (pure builders + writer)
  worker.py              queue population, lease claims, batch processor, worker loop
  cli.py                 argparse entry point (--mode run|queue|worker|stats)
sql/004_cam16_electronic_goods.sql  optical evidence and CAM16 columns + color schema grants
tests/                   parser, colour-extraction and report tests (no models needed)
scripts/install_sam3.sh  clone + editable install of SAM3
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests use synthetic images and mocked model, database and S3 interfaces.
They require no model weights, GPU, database connection or source images.
