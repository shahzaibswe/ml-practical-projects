# Project 1 · Little data, big model

**Client:** Courier company  
**Question:** How does a digit reader behave when labels are scarce, and when does extra model capacity start memorizing instead of generalizing?

The project uses sklearn's 8×8 `load_digits` benchmark as a proxy for scanned postal digits. It compares logistic regression, a large MLP with weak regularization, and the same MLP with stronger L2 regularization across six labelled-data sizes.

## Run

From the repository root:

```bash
python -m pip install -r requirements.txt
python project1_little_data_big_model/run_experiment.py
```

Outputs are written to `project1_little_data_big_model/outputs/`:

- `learning_curve_results.csv` — measured scores for every model/data-size run
- `summary.json` — validation-based selection and one final test score
- `curves.png` — the required real learning-curve figure

## Method

1. Create a stratified 80/20 train/test split with `random_state=42`.
2. Take stratified subsets of 40–1,000 rows from the training split.
3. Score each fitted model on its labelled subset and on the remaining, unused training rows.
4. Select the best model/data-size combination using only those remaining training rows.
5. Evaluate the selected model once on the untouched test split.

## Interpretation

- **Underfitting:** logistic regression has limited capacity and can plateau even when more labels are added.
- **Overfitting:** the weakly regularized large MLP can keep improving subset-train accuracy while held-out accuracy stalls or falls.
- **Fix:** stronger L2 regularization reduces the train/validation gap; the measured curves, not a claim of guaranteed improvement, show its actual effect.

## Limitations

- This is a benchmark proxy, not the courier's real parcels, cameras or postcode distribution.
- A single seed does not quantify run-to-run variance.
- The validation rows come from the same clean dataset as training; deployment drift is not represented.
