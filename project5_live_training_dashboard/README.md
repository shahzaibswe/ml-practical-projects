# Project 5 · Live Training Dashboard

**Client:** City Hospital  
**Objective:** Train a small neural network one epoch at a time, watch real loss/accuracy curves update live, evaluate on a held-out test set, and demonstrate a benchmark screening form.

> Educational decision support only. This project is not a medical device and must not be used for diagnosis or treatment.

## Run

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run project5_live_training_dashboard/app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## Workflow

1. Choose hidden layers, activation, L2 regularization, learning rate and seed in the sidebar.
2. Initialize the model, then train 1–25 epochs per click.
3. Watch training/validation loss and accuracy update during fitting.
4. Review accuracy, ROC AUC, log loss and confusion matrix on the untouched test split.
5. Optionally download the fitted model or enter five benchmark measurements in the screening form.

## Data and safeguards

- Dataset: sklearn `load_breast_cancer` (569 rows, 30 numeric features, binary malignant/benign target).
- Split: stratified 70/15/15 train/validation/test with `random_state=42`.
- `StandardScaler` is fitted only on training rows.
- The test set is not used for training or hyperparameter selection.
- One `partial_fit` call equals one epoch; each displayed point is measured, not simulated.
- No patient-identifiable information is stored or uploaded.

## Limitations

- A small benchmark MLP is not clinically validated and its probabilities are not calibrated for hospital use.
- The screening form demonstrates the software workflow only; it omits history, examination, imaging and clinician judgment.
- Local training is synchronous and intended for small classroom experiments, not production MLOps.
- No demographic subgroup audit, external validation or prospective clinical study has been performed.
