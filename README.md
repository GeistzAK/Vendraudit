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

These work once the app and tests are built:

```powershell
streamlit run app/Home.py
pytest
```

## Working together

- One branch per feature; a teammate reviews each pull request.
- Never commit datasets, scores or the review log.
- Settings go in `config.yaml`. `null` means not decided yet.
