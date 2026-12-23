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

The ten scores are each fold's validation log-loss, copied to 4 decimals from the
Task 5 ensembling notebook. They are the weights behind the 0.7644 submission: with
them, the default command reproduces that file. An earlier version of this file
held DINOv2 scores from a different training run.
