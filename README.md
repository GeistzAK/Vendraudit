# Vendraudit

A local web app that ranks procurement invoices and vendors by risk, with a plain-language reason for each flag. Flags show risk for review. They do not prove fraud.

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

Then put the Kaggle files in `data/raw/` (see [data/README.md](data/README.md)) and convert them:

```powershell
python scripts/prepare_data.py
```

## Run

```powershell
streamlit run app/Home.py
```

Run it from the repository folder, then open http://localhost:8501. Nothing leaves the computer. Test everything with `pytest`.

There are two ways to get results:

- **Finished scores.** `python -m vendraudit.pipeline --run-id c1-norule` runs the full search once (up to about 30 minutes). The app then opens these results straight away.
- **Upload in the app.** Upload `invoices` and `suppliers`, plus `labels` if you have them, and click **Run analysis**. It reuses the settings the full search chose, so it trains one model instead of 50. Without labels, only the rules and Isolation Forest run.

The screens are in `app/screens/`. What they show comes from `src/vendraudit/views.py`, and the Run button calls `src/vendraudit/analysis.py`. Each uploaded analysis is kept in `outputs/runs/`, and decisions go to `outputs/review_log.csv`. Git ignores both. To remove an uploaded analysis, delete its folder.

## Scores and evaluation

Every detector saves its scores with `make_scores` and `save_scores` from `vendraudit.scoring.score_file`. They check the shared format. Then:

```powershell
python scripts/evaluate_run.py <run_id>               # validation set, while building
python scripts/evaluate_run.py <run_id> --split test  # final numbers, once
```

Train on the `train` records in `data/processed/split.parquet` and tune on `val` only. `python scripts/make_mock_scores.py` writes made-up scores with run ID `mock`, for testing. The app doesn't list them.

## Working together

- One branch per feature; a teammate reviews each pull request.
- Never commit datasets, scores or the review log.
- Settings go in `config.yaml`. `null` means not decided yet.
