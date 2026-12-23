# Expected layout

    data/
    ├── submission_format.csv     # from the competition - defines row/column order
    ├── model_scores.csv          # model,log_loss - one row per fold prediction file
    └── predictions/
        ├── convnext_base_fold0_preds.csv   # id + 8 species columns
        ├── ...
        └── dinov2_fold4_preds.csv

`model_scores.csv` drives inverse-loss weighting and pruning. Without it only
`--strategy simple_average` runs; every other strategy stops with an error.

Each prediction filename, without `.csv`, must match a `model` value in
`model_scores.csv`.

`submission_format.csv` and the prediction CSVs are gitignored. `model_scores.csv`
is committed.
