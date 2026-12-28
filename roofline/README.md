# Roofline latency model

- `create_dataset.py` builds `reproduced_dataset.csv` from the raw spreadsheet
  `raw_results_no_eager_v1.ods`, which is not in the repository.
- `train_latency_predictor.py` trains and tests the predictors. Run it from this
  folder.
- `roofline_report.tex` and `.pdf` describe the method and results.
