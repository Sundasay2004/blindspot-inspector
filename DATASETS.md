# Dataset notes

This repository contains no third-party image datasets. Download data only from its official source and follow its current terms.

| Dataset | Role | Notes |
|---|---|---|
| [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) | Primary anomaly-localization benchmark | 15 object/texture categories; normal training images and anomalous test examples with pixel masks. CC BY-NC-SA 4.0; the source states commercial use is not allowed. |
| [VisA](https://registry.opendata.aws/visa/) | Cross-dataset evaluation | 12 object categories; image- and pixel-level annotations. Listed as CC BY 4.0 in AWS Open Data Registry; follow the original paper's citation instructions. |

Keep downloaded files under `data/` (gitignored). Do not upload dataset images or trained weights to a public repository unless you have verified that the applicable license permits redistribution.

## Suggested split protocol

1. Train on defect-free training images only.
2. Use a separate validation set to choose the anomaly threshold and review band.
3. Keep the official test images and masks untouched until final evaluation.
4. Report every category separately as well as macro averages.
5. For cross-dataset evaluation, do not tune on the target dataset's anomaly labels.
