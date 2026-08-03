# Data README

Place your **raw datasets** here (unzipped). Suggested layout:

```
data/raw/
├─ dataset_A/  # e.g., masked facial expression dataset
├─ dataset_B/  # e.g., standard FER set + synthetic masks
└─ metadata.csv
```

You will specify **where** your data lives and **how** to build the train/val/test splits in `configs/default.yaml` and run:

```bash
python scripts/make_dataset.py --config configs/default.yaml
```

This will produce:

```
data/processed/
├─ train/
├─ val/
└─ test/
```

> Remember to add a link to your dataset source in the final report.
