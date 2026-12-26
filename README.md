# Explainable CheXpert Chest X-Ray Classification (DenseNet-121 + Channel Attention)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-DenseNet--121%20%2B%20Attention-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Mean AUC](https://img.shields.io/badge/CheXpert--5%20Mean%20AUC-0.8730-success)](./outputs/reports/evaluation_report.txt)


Multi-label chest radiograph pathology classifier across **14 CheXpert labels** built with **PyTorch**, **DenseNet-121 with Channel Attention**, **Albumentations**, **Grad-CAM / Captum** saliency attribution, and threshold-calibrated clinical evaluation.

## Overview
Automated chest X-ray triage requires both strong diagnostic discrimination and visual interpretability for clinicians. This system trains a two-phase attention-augmented DenseNet-121 model on frontal CheXpert radiographs and produces per-pathology ROC-AUC, precision-recall, F1-calibrated decision thresholds, and saliency attribution grids.

## Key Features & What Makes It Different
- **Channel-Attention DenseNet-121**: Augments DenseNet-121 feature maps with channel attention across 14 CheXpert pathologies using frontal radiographs (`160x160`, uncertainty policy `"ones"`).
- **Two-Phase Transfer Learning**: Trains a frozen backbone (`3` epochs) before full end-to-end fine-tuning (`10` epochs, batch size `64`) for stable convergence.
- **Clinical Saliency Attribution**: Generates **Grad-CAM** and **Captum** heatmaps highlighting the anatomical regions driving each prediction.
- **Per-Label Threshold Calibration**: Optimizes individual decision thresholds per pathology rather than relying on a uniform `0.5` cutoff.

## System Pipeline
```mermaid
flowchart LR
  A["CheXpert Frontal Radiographs (160x160)"] --> B["Albumentations Augmentation"]
  B --> C["DenseNet-121 + Channel Attention"]
  C --> D["2-Phase Training (Frozen -> Fine-Tune)"]
  D --> E["Threshold Calibration & AUROC Evaluation"]
  D --> F["Grad-CAM / Captum Saliency Maps"]
```

## Results
Evaluated on **202 CheXpert validation samples**, achieving a **Mean CheXpert-5 Competition AUC of `0.8730`** (exceeding the `>= 0.85` clinical target):

| Competition Label | AUC | Sensitivity | Specificity | F1-Score | Optimal Threshold |
|---|---|---|---|---|---|
| **Pleural Effusion** | `0.911` | `0.875` | `0.804` | `0.762` | `0.379` |
| **Edema** | `0.901` | `0.833` | `0.875` | `0.722` | `0.500` |
| **Consolidation** | `0.878` | `0.969` | `0.629` | `0.492` | `0.427` |
| **Cardiomegaly** | `0.852` | `0.864` | `0.728` | `0.713` | `0.341` |
| **Atelectasis** | `0.823` | `0.853` | `0.654` | `0.699` | `0.408` |
| *Lung Opacity* | `0.894` | `0.795` | `0.859` | `0.838` | `0.432` |
| *No Finding* | `0.921` | `1.000` | `0.739` | `0.531` | `0.679` |

![AUROC Curves](./outputs/auroc_curves.png)
![Saliency Maps](./outputs/saliency_maps/comparison_grid.png)

## Project Structure
```
medical-xray-classification/
├── configs/config.yaml                   # Dataset, DenseNet-121+Attention, and training config
├── src/                                  # Model, dataset, and evaluation modules
├── main.py                               # Training, evaluation, and saliency entrypoint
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
- `Fracture` had insufficient positive validation examples in the 202-image split, and `Lung Lesion` (`AUC 0.124`) reflects class imbalance; scaling input resolution and applying focal loss is planned.

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)

## Citation
```bibtex
@misc{rehman2026chexpertattention,
  title={Explainable CheXpert Chest X-Ray Classification with Channel-Attention DenseNet-121},
  author={Rehman, Hafiz Abdul},
  year={2026},
  howpublished={\url{https://github.com/Abdul-Insighht/medical-xray-classification}}
}
```
