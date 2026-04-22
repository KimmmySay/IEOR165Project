# IEOR 165 Spring 2026 Project

House price prediction using OLS, Ridge, and Nadaraya-Watson kernel regression.

## Files

- `analysis.py` — main script: loads data, fits all three models, runs 5-fold CV for ridge λ and NW bandwidth h, saves plots and results
- `project_dataset_housing.csv` — the housing dataset (545 listings, 12 predictors)
- `requirements.txt` — Python dependencies
- `outputs/` — generated results and plots (`results.json`, `ridge_cv.png`, `nw_cv.png`, `nw_fit.png`)

## Reproduce

```bash
pip install -r requirements.txt
python3 analysis.py
```

This regenerates every number and plot in `outputs/`. All randomness is seeded with `random_state = 42`.

## Models

1. **OLS** — closed form, all 13 features
2. **Ridge** — λ chosen by 5-fold CV over a log grid `[1e-3, 1e6]`
3. **Nadaraya-Watson** — Gaussian kernel on `area` (the feature most correlated with price), bandwidth h chosen by 5-fold CV
