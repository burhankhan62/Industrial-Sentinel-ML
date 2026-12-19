# Industrial Sentinel ML

An educational predictive maintenance project that estimates Remaining Useful Life (RUL), in operating cycles, from NASA C-MAPSS FD001 engine histories.

**Course:** AI-211 · GIK Institute · Fall 2026  
**Team:** Burhan Khan and Maaz Ali

## Method

The project follows the proposal's supervised regression workflow. It uses cycle, operating settings, and sensor readings as inputs, and calculates RUL from each training engine's last cycle. Three models are compared: Linear Regression, Decision Tree Regression, and Random Forest Regression.

The validation split keeps each engine in one group to avoid mixing its cycles between training and validation. The model with the lowest validation MAE is selected. It is then trained on all FD001 training engines and evaluated on the official test set. The report includes MAE, RMSE, and R².

## Setup

Use Python 3.10 or newer. The FD001 raw files are included under `data/raw/`.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Train and evaluate

From the repository root:

```bash
python train_model.py
```

This writes the selected model to `models/best_model.joblib` and metrics to `results/model_metrics.json`.

To inspect actual and predicted RUL for each official test engine:

```bash
python compare_test_predictions.py
```

The comparison is saved to `results/test_predictions.csv`.

## Prediction page

Run `python train_model.py` first to create the model and current metrics, then start the app:

```bash
python -m streamlit run app.py
```

The page accepts a CSV engine history or one manually entered reading. A CSV needs `cycle`, `setting_1` through `setting_3`, and `sensor_1` through `sensor_21`. `engine_id` is optional for one engine and required when a file contains multiple engines. Use **Download CSV template** to get the expected column names.

The app displays the official test MAE, RMSE, and R² from the latest training run.

## Notebooks

1. `01_Data_Exploration.ipynb` — inspect the raw data.
2. `02_Data_Preparation.ipynb` — create RUL labels and prepare model inputs.
3. `03_Model_Training_Evaluation.ipynb` — compare the three proposed models.
4. `04_Prediction_Demo.ipynb` — inspect test predictions and launch the app.

The notebooks use the shared code in `industrial_sentinel/pipeline.py` and `train_model.py`.
