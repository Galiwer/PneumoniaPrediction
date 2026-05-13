# Pneumonia Prediction

## Overview

A lightweight Python project that demonstrates how to build, train, and evaluate a deep learning model for detecting pneumonia from chest X‑ray images. The repository contains:
- **Data utilities** (`src/dataloader.py`) for loading and preprocessing the dataset.
- **Model definition** in the `model/` package.
- **API** (`api/`) exposing the model as a simple FastAPI service.
- **Streamlit** app (`streamlit_app.py`) for an interactive UI.
- **Scripts** for training, inference and evaluation.

The goal is to provide a clear, well‑structured reference implementation that can be easily extended for research or production use.

---

## Table of Contents

- [Installation](#installation)
- [Dataset](#dataset)
- [Training](#training)
- [Inference & API](#inference--api)
- [Streamlit Demo](#streamlit-demo)
- [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

---

## Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/PneumoniaPrediction.git
cd PneumoniaPrediction

# Create a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate  # macOS / Linux
# .venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

> **Tip**: The project is tested on Python 3.10+. Ensure you have the correct version before proceeding.

---

## Dataset

The model is trained on the publicly available **Chest X‑Ray Images (Pneumonia)** dataset from Kaggle:

- URL: https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia
- Directory structure expected by the loader:

```
Dataset/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

Place the downloaded `chest_xray` folder inside the `Dataset/` directory. The `src/dataloader.py` script will automatically locate it.

---

## Training

The training script lives in `src/train.py` (or run via the provided Makefile target).

```bash
python src/train.py \
    --data-dir Dataset/chest_xray \
    --epochs 30 \
    --batch-size 32 \
    --lr 1e-4 \
    --output-dir models
```

Key arguments:
- `--data-dir` – Root of the dataset.
- `--epochs` – Number of training epochs.
- `--batch-size` – Mini‑batch size.
- `--lr` – Learning rate for the optimizer.
- `--output-dir` – Folder where the trained model weights are saved.

Training logs are stored as TensorBoard events in `runs/`.

---

## Inference & API

A FastAPI service is provided under `api/`.

```bash
uvicorn api.main:app --reload
```

The API exposes two endpoints:
- `POST /predict` – Accepts a base64‑encoded image and returns a pneumonia probability.
- `GET /health` – Simple health‑check.

Example request (using `curl`):

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"image": "<base64‑string>"}'
```

---

## Streamlit Demo

Run the interactive demo with:

```bash
streamlit run streamlit_app.py
```

The app lets you upload an X‑ray, see the model’s prediction, and visualise the activation heatmap.

---

## Evaluation

A helper script `src/evaluate.py` calculates accuracy, precision, recall, and ROC‑AUC on the test split.

```bash
python src/evaluate.py --data-dir Dataset/chest_xray --model-path models/best_model.pth
```

Results are printed to the console and also saved as `reports/evaluation.json`.

---

## Project Structure

```
PneumoniaPrediction/
├─ api/                # FastAPI service
│   ├─ main.py
│   └─ ...
├─ model/              # Model architecture & utilities
│   └─ ...
├─ src/                # Training / inference scripts
│   ├─ dataloader.py
│   ├─ train.py
│   ├─ evaluate.py
│   └─ ...
├─ reports/            # Evaluation outputs & logs
├─ Dataset/            # Place the chest‑xray dataset here
├─ requirements.txt
├─ streamlit_app.py
└─ README.MD
```

---

## Contributing

Contributions are welcome! Please follow these steps:
1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/awesome-feature`).
3. Write tests for new functionality.
4. Ensure all existing tests pass (`pytest`).
5. Submit a pull request with a clear description of changes.

---

## License

This project is licensed under the **MIT License** – see the [LICENSE](LICENSE) file for details.

---

*Happy coding! 🚀*
