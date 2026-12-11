# Data card

## Data expected by the training script

RGB product images from a consistent product category and capture setup. Training inputs must be defect-free. A separate normal-only calibration set is recommended to choose the image threshold. Ground-truth defect masks are used only by the evaluation script.

## Source and licensing

The repository ships only a small written SOP example, not product images. Public benchmark sources, terms, and split guidance are recorded in [DATASETS.md](../DATASETS.md). Verify the license and attribution for every dataset and model weight before reuse or publication.

## Quality and bias risks

Images from a single camera, product variant, or lighting setup may not represent other production conditions. Correlated frames can inflate scores if split across train and test. Include variation in approved capture conditions and report category-specific performance.

## Privacy

Do not upload people, labels containing customer information, proprietary product imagery, or personally identifying material to a public demo. The sample app does not persist uploaded images, but deployment infrastructure may log requests; review hosting settings before using real data.
