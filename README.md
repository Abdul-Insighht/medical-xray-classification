# Explainable CheXpert Chest X-Ray Classification (DenseNet-121 + Channel Attention)

Multi-label chest radiograph pathology classifier across **14 CheXpert labels** built with **PyTorch**, **DenseNet-121 with Channel Attention**, **Albumentations**, **Grad-CAM / Captum** saliency attribution, and threshold-calibrated clinical evaluation (`main.py`, `configs/config.yaml`, `src/`).

## Overview
Automated chest X-ray triage requires both high diagnostic discrimination on key pathologies and visual interpretability for clinicians. This system trains a two-phase attention-augmented DenseNet-121 model on frontal CheXpert radiographs and produces per-label ROC-AUC, PR, F1-calibrated decision thresholds, and saliency attribution grids.

## Key Features & What Makes It Different
- **DenseNet-121 + Channel Attention (`configs/config.yaml`)**: Enhances standard DenseNet-121 feature maps with channel attention across 14 CheXpert pathologies (`image_size: 160`, `frontal_only: true`, `uncertainty_policy: "ones"`).
- **Two-Phase Transfer Learning**: Trains for `3` frozen-backbone epochs (`epochs_frozen: 3`) followed by `10` full fine-tuning epochs (`epochs_finetune: 10`, `batch_size: 64`).
- **Clinical Interpretability**: Generates **Grad-CAM** & **Captum** saliency maps (`outputs/saliency_maps/comparison_grid.png`) alongside view-specific reports (`view1_frontal_report.txt`, `view2_lateral_report.txt`, `view3_lateral_report.txt`).
- **Threshold Calibration (`outputs/thresholds.json`)**: Optimizes per-pathology classification thresholds rather than using a naive `0.5` cutoff.

## Results (`outputs/reports/evaluation_report.txt` & `outputs/metrics.csv`)
Evaluated on **202 CheXpert validation samples** (`160x160`, `uncertainty_policy: ones`), achieving a **Mean CheXpert-5 Competition AUC of `0.8730`** (exceeding the `>= 0.85` target):

| Competition Label | AUC | Sensitivity | Specificity | F1-Score | Optimal Threshold |
|---|---|---|---|---|---|
| **Pleural Effusion** | `0.911` | `0.875` | `0.804` | `0.762` | `0.379` |
| **Edema** | `0.901` | `0.833` | `0.875` | `0.722` | `0.500` |
| **Consolidation** | `0.878` | `0.969` | `0.629` | `0.492` | `0.427` |
| **Cardiomegaly** | `0.852` | `0.864` | `0.728` | `0.713` | `0.341` |
| **Atelectasis** | `0.823` | `0.853` | `0.654` | `0.699` | `0.408` |
| *Additional Highlight: Lung Opacity* | `0.894` | `0.795` | `0.859` | `0.838` | `0.432` |
| *Additional Highlight: No Finding* | `0.921` | `1.000` | `0.739` | `0.531` | `0.679` |

![AUROC Curves](./outputs/auroc_curves.png)
![Saliency Maps](./outputs/saliency_maps/comparison_grid.png)

## Project Structure
```
medical-xray-classification/
├── configs/config.yaml                   # Dataset, DenseNet-121+Attention, and 2-phase training config
├── src/                                  # Model (CheXpertModel), dataset, and evaluation modules
├── main.py                               # Training, evaluation, and saliency generation entrypoint
├── outputs/
│   ├── metrics.csv                       # Per-label AUC, AP, sensitivity, specificity, F1, threshold
│   ├── reports/evaluation_report.txt     # CheXpert-5 & 14-label clinical evaluation summary
│   ├── auroc_curves.png                  # ROC curves
│   ├── confusion_matrices.png            # Per-label confusion matrices
│   ├── training_curves.png               # Loss & metric curves
│   └── saliency_maps/                    # Grad-CAM / Captum pathology heatmaps
└── requirements.txt
```

## Tech Stack
Python · PyTorch · DenseNet-121 · Albumentations · `grad-cam` · Captum · NumPy · Matplotlib · PyYAML

## Installation & Usage
```bash
git clone https://github.com/Abdul-Insighht/medical-xray-classification.git
cd medical-xray-classification
pip install -r requirements.txt
python main.py
```

## Limitations & Future Work
- `Fracture` had insufficient positive validation samples in the 202-image split (`nan` in `evaluation_report.txt`), and `Lung Lesion` (`AUC 0.124`) reflects severe class imbalance. Scaling to higher resolution (`224x224` / `320x320`) with focal/class-balanced loss is a natural next step.

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)
