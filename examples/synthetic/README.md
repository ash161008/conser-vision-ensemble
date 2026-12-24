# Synthetic example

Random numbers in the same layout as the real data: 3 made-up models, 8 made-up
image ids and invented scores. Nothing here comes from the competition, and the
output means nothing. It only shows that the pipeline runs.

    python run.py --data-dir examples/synthetic --strategy all

`model_c` has a score above the 0.95 limit, so the pruned strategies drop it.
