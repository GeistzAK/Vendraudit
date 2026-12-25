# Data

Datasets stay on your own laptop. Git ignores `raw/` and `processed/`.

## Procurement Invoice Fraud Dataset (Kaggle)

- Source: https://www.kaggle.com/datasets/tokelomashile2/procurement-invoice-fraud-dataset
- Download date: 2026-12-24
- Dataset version: v1, generated 2025-12-14 (from its `manifest.json`)
- Licence: to confirm on the Kaggle page

Put the extracted files in `data/raw/`, either directly or in one subfolder. The `images/` folder is not used. To reprint everything below, run `python scripts/inspect_dataset.py`.

Then run `python scripts/prepare_data.py`. It checks the files and writes the canonical tables to `data/processed/`. Kaggle columns with no canonical home go to `source_invoice` and `source_vendor`. Those listed in `LABEL_RULE_COLUMNS` (in the adapter) are what the labels were made from (see [the leakage check](../results/leakage_check.md)).

## Why this dataset

Decided on 2026-12-25: stay with this dataset for the Capstone 1 prototype even though it fails C3. Vendor-employee collusion is left to Capstone 2.

## What it contains

- 300,000 invoices from 2023, all in ZAR, with 2,000 suppliers and 50 departments. Every table joins with no missing or repeated keys.
- 66,410 invoices (22.14%) are labelled as fraud, so fraud is not rare here. A random ranking already scores about 0.22 on precision@k.
- The provided split is by date: 70% train, 10% validation, 20% test, with a similar fraud rate in each (22.0% to 22.6%). All 2,000 suppliers appear in every part.
- We use our own split instead: 60% train, 20% validation, 20% test, random and stratified by label (22.14% in each), agreed on 2026-12-25. It mixes dates, so it doesn't test how a detector does on later invoices.
- Every supplier has at least one invoice labelled as fraud, and there are no supplier labels, so supplier rankings can't be scored yet.

## Selection criteria (Chapter 3, Table 3.5)

| Criterion | Result |
| --- | --- |
| C1. Procurement or accounts payable records | Met: supplier invoices with department, amount, date and payment terms |
| C2. Separate entities that can be joined | Partly met: invoices, suppliers and departments join. No employees, purchase orders, goods receipts or payments |
| C3. Attributes linking vendors to employees | Not met: no employee table, and no bank account, address, phone, email or tax ID |
| C4. Overlap with our four fraud types | Partly met: see below |
| C5. Labels made by planting fraud, not by rules | Not met: five rules reproduce the labels with F1 0.954 (E2), and the labels differ from the rules on exactly 6,000 invoices (2.00%), which looks like added noise |
| C6. Licence allows academic use | To check |

## Fraud types covered

Counts are invoices labelled as fraud, by `fraud_type`.

| Our fraud type | In this dataset |
| --- | --- |
| Fictitious vendor | `GHOST_SUPPLIER` (12,344), at supplier level only, with no approving employee |
| Duplicate or split invoice | `SPLIT` (41,477) and `DUPLICATE` (70) |
| Vendor-employee collusion | Not covered |
| PO-invoice mismatch | Not covered: there are no purchase orders. `INFLATED` (5,466) is the closest, a high amount rather than a mismatch |

Outside our scope: `DOC_TAMPER` (2,330). A further 4,723 invoices are labelled as fraud with type `NONE` and no reason.

## What the Capstone 2 generator must add

Employees and approvers, purchase orders, goods receipts, payments, invoice numbers, quantities and unit prices, the five linking attributes, collusion and PO-invoice mismatch cases, more duplicates, a lower fraud rate, and labels set by origin.
