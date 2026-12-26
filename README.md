# Explainable Medical X-Ray Classification (PyTorch + Grad-CAM + Captum)

Deep learning classification pipeline for medical X-ray diagnostics with built-in visual explainability using **Grad-CAM** and **Captum** attribution maps.

## Uniqueness & Key Features
- **Clinical Interpretability**: Integrates `grad-cam` and `captum` to highlight the exact anatomical regions driving model predictions rather than acting as a black-box classifier.
- **Config-Driven Training**: Uses `albumentations` medical image augmentations and modular configuration (`configs/`, `src/`, `main.py`).

## Quick Start
```bash
git clone https://github.com/Abdul-Insighht/medical-xray-classification.git
cd medical-xray-classification
pip install -r requirements.txt
python main.py
```

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)
