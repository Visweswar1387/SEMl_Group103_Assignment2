# House Price Prediction - SEML Assignment II (Group 103)

## Layout

    src/house_price_ml/     application package
    tests/                  pytest tests
    research/               research baseline
    lint_demo/              Point 4 lint evidence
    notebooks/              execution notebook
    data/                   dataset
    models/                 model artifacts

## Requirements

| Point | Evidence |
|---|---|
| 1 | `src/house_price_ml/` |
| 2 | `research/` and `src/house_price_ml/` |
| 3 | logging and custom exceptions |
| 4 | `lint_demo/`, `.flake8`, `pyproject.toml` |
| 5 | `src/house_price_ml/api_fastapi.py`, `schemas.py` |
| 6 | `tests/` |
| 7 | `tests/test_ml_training.py`, `tests/test_ml_inference.py` |
| 8 | `metrics.py`, `monitoring.py` |
| 9 | `monitoring.py`, `schemas.py` |

## Setup

    pip install -r requirements.txt

## Run

Train:

    python -m house_price_ml.modeling

Web UI:

    python app.py

FastAPI:

    uvicorn house_price_ml.api_fastapi:app --reload --port 8000

Tests:

    pytest

Formatting and linting:

    isort src tests research app.py
    black src tests research app.py
    flake8 src tests research app.py

The execution notebook is in `notebooks/Group103_Assignment2_Final_Execution_Notebook.ipynb`.
