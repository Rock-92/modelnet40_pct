# Data Directory

Place the ModelNet40 point-cloud files here when running locally:

```text
data/
  train_points.npy   # (9843, 2048, 3), float32
  train_labels.npy   # (9843,), int32/int64
  test_points.npy    # (2468, 2048, 3), float32
  categories.txt     # optional class-name list
```

Raw `.npy` files are intentionally ignored by `.gitignore` and should not be
committed to the open-source repository.
