# Project: Terranox AI - Uranium Discovery PoC Pipeline

## 🎯 Objective
Build a proof-of-concept Machine Learning pipeline tailored for modern mineral (uranium) discovery. The goal is to process multi-spectral satellite imagery and open-source geological/radiometric data to identify geospatial anomalies. 
This project demonstrates applied Computer Vision and Self-Supervised Learning (SSL) for geospatial data, directly aligning with Terranox AI's mission.

## 🛠 Tech Stack
- **Language:** Python 3.10+
- **Deep Learning:** PyTorch, torchvision
- **Geospatial & Data:** Rasterio, GeoPandas, NumPy, OpenCV
- **Modeling:** Self-Supervised Learning (SimCLR or Masked Autoencoders) for feature extraction on unlabeled data.

## 🚀 Tasks for Claude Code
Please act as an Expert AI/ML Engineer and initialize this project by completing the following tasks:

### 1. Project Scaffolding
Create the following directory structure and necessary blank `__init__.py` files:
```text
terranox_poc/
├── data/               # Raw and processed geospatial data (ignored in git)
├── src/
│   ├── data/           # Data loaders and geospatial preprocessing (Rasterio/GeoPandas)
│   ├── models/         # PyTorch model definitions (SSL architecture)
│   ├── training/       # Training loops and loss functions
│   └── utils/          # Visualization and metrics
├── notebooks/          # Jupyter notebooks for EDA and visualization
├── requirements.txt
└── main.py