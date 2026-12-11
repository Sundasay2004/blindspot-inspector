# Model card: BlindSpot Inspector Patch Memory Detector

## Intended use

Educational and portfolio demonstration of normal-only visual anomaly detection on product imagery. It is intended to help a reviewer inspect candidate regions in a controlled evaluation setting.

## Out of scope

Autonomous product release/rejection, safety-critical inspection, real factory deployment without validation, identifying root causes, and claiming defect types from appearance alone.

## Method

A frozen ImageNet-pretrained ResNet18 produces intermediate spatial features. L2-normalized patch descriptors from defect-free images form a memory bank. At inference, each patch is scored by its nearest cosine distance to the memory bank. The 99th percentile of the upsampled anomaly map is the image score. A threshold is estimated from a normal-only calibration set. This readable reference implementation omits several efficiency and coreset optimizations in the PatchCore paper.

## Evaluation

Evaluate image and pixel metrics on held-out data. Report per-category results, threshold-selection method, image rejection rates, hardware, and latency. Never select a threshold on test labels. The repository does not publish benchmark results until the model has actually been run on the stated data.

## Known limitations

- ImageNet features may not represent subtle manufacturing defects.
- The memory bank and nearest-neighbor score can be sensitive to camera/lighting shifts.
- The blur/exposure gate uses simple global heuristics and requires product-specific calibration.
- Pixel heatmaps indicate unusual feature regions, not a defect taxonomy or causal explanation.
- A threshold derived from normal examples can still miss defect modes or over-flag harmless variation.
- SOP retrieval uses TF-IDF and returns evidence excerpts; it does not infer instructions.

## Human oversight

The UI routes scores near or above the threshold to review. Treat all outputs as decision support. A qualified reviewer owns the final label. Feedback is saved as a log and is not automatically used for retraining.

## Model/data lineage

Record the dataset/version, product category, camera setup, training and calibration splits, pretrained-weight identifier, code commit, and metrics for each model artifact. Do not commit proprietary images or trained weights without permission.
