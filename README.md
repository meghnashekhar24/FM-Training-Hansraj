# Foundation model assignment: pragmatiq on the 10k bank dataset

Work done on a shared A10G GPU machine: convert client tables to pragmatiq's input format,
validate the tokenized data, pretrain a small model, and predict default with its embeddings.
No data, models or credentials are in this repo.

## Contents
| File | What it is |
| --- | --- |
| `mapping.yaml` | Intake mapping: how the 12 client tables become `events.parquet` and `profiles.parquet` (skipped fraud/collections tables, product snapshot handling, merchant enrichment) |
| `run_pipeline.sh` | The commands in order: intake, validate, tokenize, pretrain, embed |
| `notebooks/foundation_model_data_pipeline_validation.ipynb` | Tokenizer-output quality checks, run on our shards: 43 PASS, 3 SKIPPED, overall PASS |
| `downstream_cut.py` | Labels, 5-fold cross-validation and metrics for the default task |

## Method
- Data: 10,000 customers, 12 tables, 2025-10-01 to 2028-09-30.
- Intake with clock `--now 2027-10-01`, so the model sees no event after the cut date.
- pragmatiq `small` model, 261 pretraining steps (final loss 2.56, masked-token accuracy 54%).
- Embeddings: 9,382 customers x 192 numbers (618 customers have no events before the cut).
- Label: 90 or more days past due in the 12 months after 2027-10-01. The 135 customers already
  delinquent before the cut are dropped. Result: 9,247 customers, 42 defaulters (0.45%).

## Results (5-fold cross-validation, bootstrap 95% ranges)
| Model | ROC-AUC | PR-AUC | Recall in top 5% |
| --- | --- | --- | --- |
| Logistic regression | 0.776 [0.710-0.834] | 0.015 [0.009-0.033] | 0.190 [0.064-0.300] |
| GBDT (LightGBM) | 0.618 [0.530-0.705] | 0.008 [0.005-0.017] | 0.095 [0.020-0.200] |
| MLP | 0.503 [0.418-0.592] | 0.005 [0.003-0.009] | 0.071 [0.000-0.162] |

Only logistic regression is clearly above chance. With 42 defaulters the ranges are wide,
and pretraining was short, so these are first results.

## Reproduce
Needs Python 3.11, torch, pragmatiq (github.com/dynamiq-ai/pragmatiq) and the fluxtra-intake
package supplied with the assignment. Raw tables go in `~/project/raw`. Then run `run_pipeline.sh`
and `python downstream_cut.py`. Paths inside the scripts point at our machine; edit them.

## Refinements

Extra experiments run after the first end-to-end pipeline, scored with the same customers and folds
(`eval_embeddings.py`: repeated 5-fold cross-validation, paired bootstrap; targets `default90`, 42 positives,
and `early30`, 160 positives).

| Change | Result |
| --- | --- |
| 5 epochs of pretraining instead of 1 (`cfg_ep5.yaml`) | Masked-token accuracy 0.54 to 0.75, but downstream not better; worse on `default90` (gradient boosting -0.121 ROC-AUC). Not adopted. |
| Event-average readout joined to `[USR]` (`embed_readout.py`, `cat`) | Small gain in all four tests (+0.005 to +0.036), firm in one (`early30`, logistic regression, +0.011). Adopted. |
| Plain-table baseline (`make_features.py`) | Beats the embeddings: `all` 0.868 / 0.840 / 0.838 ROC-AUC against `cat` 0.756 / 0.722 / 0.692. Almost all signal is in the bank fields; `credit_score_internal` alone scores 0.878 on `default90`. |
| Embedding joined to the table (`hybrid`) | Slightly worse than the table alone. |

Scripts: `eval_embeddings.py name=path.parquet ...` scores embedding sets; `embed_readout.py <tokenized> <run> <prefix>` writes the `usr`, `mean` and `cat` readouts; `make_features.py` builds the plain-table features from `intake_cut/events.parquet`.
