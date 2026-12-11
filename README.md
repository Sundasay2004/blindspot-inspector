# BlindSpot Inspector

**Shift-aware visual inspection with evidence-grounded review.**

BlindSpot Inspector is a portfolio-grade prototype for industrial visual quality inspection. It learns a model of defect-free products, flags unusual image regions, checks whether an image is suitable for inspection, retrieves relevant passages from local SOPs, and keeps uncertain decisions in a human-review queue.

> Research prototype. It is not validated for production quality control or safety-critical decisions. A benchmark result is not a guarantee for a real camera, factory, or product.

![Synthetic-only model walkthrough showing an input, anomaly heatmap, and generated mask.](docs/assets/synthetic_demo_preview.jpg)

The preview uses generated surface images only. It demonstrates the workflow and must not be read as a real-world performance claim.

### Sample media

The [dashboard result preview](docs/assets/dashboard_result_preview.jpg) and [10-second sample walkthrough](docs/assets/sample_inspection_walkthrough.mp4) are rendered from an actual model inference on the generated `sample_000.png` image. They show the sample decision, heatmap, quality gate, and retrieved SOP passage. They are **not screenshots or a screen recording of the running Streamlit interface**. All sample media uses synthetic data and is not a factory benchmark.

## What makes this more than an anomaly heatmap

- **Quality gate:** rejects blurry, underexposed, overexposed, or undersized images before model scoring.
- **Few/no-defect training:** PatchCore-style nearest-neighbor scoring learns from normal examples only.
- **Localization:** returns a pixel anomaly map as well as an image-level score.
- **Shift awareness:** reports image quality and a borderline-score review band; widespread unusual regions raise a possible camera, lighting, or product-version shift warning.
- **Evidence-linked guidance:** local SOP retrieval returns exact source and section references. It does not invent repair instructions.
- **Review loop:** reviewers can record accept/reject decisions and notes as JSONL for later analysis and retraining.
- **Reproducible evaluation:** benchmark script reports image AUROC, pixel AUROC, and operating-point measures where masks are available.

## Architecture

```mermaid
flowchart LR
  A[Camera image] --> B[Quality and shift checks]
  B -->|pass| C[Patch feature anomaly model]
  B -->|fail| H[Human review]
  C --> D[Score and heatmap]
  D --> E[SOP retrieval with citations]
  E --> F[Inspection report]
  F --> H
  H --> G[Feedback log]
  G --> C
```

## Stack

Python, PyTorch, torchvision, OpenCV, FastAPI, Streamlit, scikit-learn, Pydantic, Docker.

## Quick start

Python 3.11 is recommended. Install the project and launch the API:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
uvicorn blindspot_inspector.api:app --reload
```

Open `http://127.0.0.1:8000/docs` to use the API. The model is intentionally not bundled with this source repository. Fit it on **defect-free training images** and preferably a separate normal-only calibration directory:

```bash
python scripts/train.py --normal-dir data/my_product/train/good \
  --calibration-dir data/my_product/validation/good --output artifacts/model.pt
```

Set `BLINDSPOT_MODEL_PATH=artifacts/model.pt` before starting the API. Add SOP documents as UTF-8 `.txt` or `.md` files under `manuals/`; retrieval citations use the filename and heading/paragraph label. For an interactive frontend, run:

```bash
streamlit run app/streamlit_app.py
```

The Streamlit app calls the running API at `BLINDSPOT_API_URL` (default `http://127.0.0.1:8000`).

## Model comparison

Train the lightweight classical baseline with the same training and calibration folders:

```bash
python scripts/train.py --backend patch_stats \
  --normal-dir data/my_product/train/good \
  --calibration-dir data/my_product/validation/good \
  --output artifacts/patch_stats.joblib
```

Evaluate each saved model on the identical test images and masks. Use `--backend patch_stats` for the baseline run and set `BLINDSPOT_MODEL_BACKEND=patch_stats` when serving that model. The output includes image/pixel AUROC and average precision, false-reject rate, defect recall, and mean inference time. Keep thresholds and splits identical across comparisons.

## Dataset evaluation

For a quick walkthrough without third-party images, generate a small **synthetic-only** demo set:

```bash
python scripts/make_demo_data.py
python scripts/train.py --backend patch_stats \
  --normal-dir data/synthetic_demo/train/good \
  --calibration-dir data/synthetic_demo/validation/good \
  --output artifacts/demo.joblib
```

For a synthetic-only preview using the PatchCore-style model, train it on the generated normal images and export the labeled walkthrough:

```bash
python scripts/train.py --normal-dir data/synthetic_demo/train/good \
  --calibration-dir data/synthetic_demo/validation/good \
  --output artifacts/patch_memory_demo.pt
python scripts/export_demo_figure.py
python scripts/export_demo_media.py
```

Synthetic examples are only for demonstrating the workflow. Do not describe their scores as industrial benchmark results.

Download a dataset from its official source, accept its terms, and keep the data outside this repository. Then adapt the category paths to the dataset's documented layout:

```bash
python scripts/evaluate_folder.py \
  --images data/category/test \
  --masks data/category/ground_truth \
  --model artifacts/model.pt \
  --output reports/category_metrics.json
```

MVTec AD contains 15 object/texture categories and pixel-precise anomaly annotations; its terms prohibit commercial use. VisA provides image- and pixel-level annotations and is listed under CC BY 4.0; check the dataset source for attribution requirements. This repository does not redistribute either dataset. See [DATASETS.md](DATASETS.md).

## Evaluation protocol

Do not report a single accuracy number. Compare the classical patch-statistics baseline (Isolation Forest) with the PatchCore-style model on held-out product categories. Run the benchmark once per model and category, keeping images, masks, and split protocol fixed. Report:

- image AUROC and average precision;
- pixel AUROC and pixel average precision;
- false-reject rate at a selected defect recall;
- percentage of images routed to human review;
- image-quality rejection rate by blur/exposure condition;
- latency per image on CPU and GPU, with hardware recorded;
- SOP retrieval hit rate on a small, manually checked query set.

Thresholds must be selected using a validation set, not the test set. Include category-wise results and confidence intervals; avoid training/test leakage across near-duplicate images.

## API

- `GET /health` — service and model status.
- `POST /inspect` — multipart image upload; returns quality status, score, decision, heatmap PNG (base64), cited SOP passages, and possible broad-shift warnings.
- `POST /feedback` — append a human review outcome to JSONL.

Example response fields are defined in `src/blindspot_inspector/schemas.py`. If high anomaly scores span much of the image, the API raises a broad appearance-shift warning; this heuristic needs category-specific validation.

## Repository map

```text
src/blindspot_inspector/  image quality, anomaly model, SOP retrieval, API schemas
app/                      Streamlit review UI
scripts/                  training and benchmark entry points
manuals/                  sample SOP and retrieval demo
docs/                     model card, data card, and system notes
```

## Limitations and next steps

The included model is a transparent educational PatchCore-style implementation, not a reimplementation of every published optimization. Pretrained weights require network access on first fit. Lighting, camera angle, product revision, and unseen defect types can change scores; use a separate validation set and human review. The current feedback file records labels but does not update the model automatically. A responsible next step is an audited retraining workflow with versioned data and approval.

## Citation

If you use the benchmark datasets, cite their original papers and follow the relevant licenses. See [DATASETS.md](DATASETS.md). Model details and intended-use limits are in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## License

Source code: MIT. Dataset and pretrained-weight terms remain separate and are not relicensed by this repository.
