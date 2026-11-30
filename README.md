# ML Practical Projects

Two completed projects for the 20-mark practical activity:

1. **Project 5 — Live Training Dashboard (compulsory):** a Streamlit hospital decision-support dashboard with epoch-by-epoch neural-network training, live curves, held-out evaluation and a benchmark screening form.
2. **Project 1 — Little data, big model (optional):** a courier digit-reader study of underfitting, overfitting and regularization using real learning curves.

## Repository map

```text
.
├── README.md
├── requirements.txt
├── project1_little_data_big_model/
│   ├── README.md
│   ├── run_experiment.py
│   └── outputs/
│       ├── curves.png
│       ├── learning_curve_results.csv
│       └── summary.json
├── project5_live_training_dashboard/
│   ├── README.md
│   ├── app.py
│   └── training.py
├── screenshots/
│   ├── project1_learning_curves.png
│   ├── project5_initial.png
│   ├── project5_live_dashboard.png
│   └── project5_results.png
└── tests/
    └── test_projects.py
```

## Setup

Python 3.12 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install -r requirements.txt
```

Both projects use sklearn's built-in datasets, so no dataset download, API key, GPU or private patient data is required.

## Run Project 1

```bash
python project1_little_data_big_model/run_experiment.py
```

Measured result: the stronger-regularization MLP trained on 1,000 labels achieved **99.44%** on unused training rows and **97.22%** on the untouched 360-row test set. See `outputs/summary.json` and the real curves in `outputs/curves.png`.

## Run Project 5

```bash
python -m streamlit run project5_live_training_dashboard/app.py
```

Open the local URL printed by Streamlit. Initialize the model, train five epochs, and inspect the live loss/accuracy curves, test metrics, confusion matrix and screening form.

Measured five-epoch dashboard run (seed 42, `32,16`, ReLU, alpha `0.001`, learning rate `0.001`):

- Validation accuracy: **96.47%**
- Validation log loss: **0.1825**
- Test accuracy: **97.67%** (84/86)
- Test ROC AUC: **0.999**
- Test log loss: **0.1696**

These are benchmark results, not clinical performance claims.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests check data-split sizes, stratification, one-epoch behaviour, cumulative epoch numbering, evaluation output and reproducibility artifacts.

## Screenshots

- `screenshots/project1_learning_curves.png` — actual generated learning curves.
- `screenshots/project5_initial.png` — dashboard before training.
- `screenshots/project5_live_dashboard.png` — five-epoch live curves, metrics and screening workflow.
- `screenshots/project5_results.png` — full results view.

To recapture dashboard screenshots, start Streamlit and run `python capture_dashboard.py`. This optional script requires Playwright and an installed Google Chrome executable; it is not required to run either project.

## Objectives and design decisions

- Keep all preprocessing inside the training workflow and prevent test leakage.
- Make model behaviour visible through measured curves rather than static claims.
- Separate validation-based choices from final test evaluation.
- Use small, CPU-friendly models that run on a normal laptop.
- Label educational medical use clearly and avoid implying clinical validation.

## Limitations

- Both datasets are clean benchmark proxies, not the clients' real operational data.
- Results use one fixed seed and do not include confidence intervals or subgroup audits.
- Project 1 does not model camera noise, handwriting drift or changing postcode formats.
- Project 5 is not calibrated or externally validated for clinical use; its screening form is a software demonstration only.
- Streamlit session state is in memory, so refreshing the page starts a new run.

## Author

Shahzaib Shaikh  
Trainee ID: TRN-2026-001109
