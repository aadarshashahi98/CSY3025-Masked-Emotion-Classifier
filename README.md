# CSY3025 – Masked Emotion Classifier

Deep-learning image classifier to recognise **at least 5 emotions** from **close‑up masked faces** using **Keras/TensorFlow**. Includes data pipeline, training, evaluation, bias analysis, and (optional) Streamlit demo app.

> Scaffold generated on August 28, 2025.

## Folder Structure

```
CSY3025-Masked-Emotion-Classifier/
├─ configs/
│  ├─ default.yaml
│  └─ model/
│     ├─ baseline_cnn.yaml
│     └─ mobilenetv2.yaml
├─ data/
│  ├─ raw/           # put raw downloads here (unzipped)
│  ├─ interim/       # intermediate outputs (e.g., cropped faces, masked variants)
│  ├─ processed/     # final train/val/test directories
│  └─ external/      # any third-party assets (labels, masks, metadata)
├─ notebooks/
│  ├─ 01_eda_data_checks.ipynb
│  ├─ 02_train_baseline.ipynb
│  ├─ 03_evaluate_bias.ipynb
│  ├─ 04_in_the_wild_testing.ipynb
│  └─ 05_export_tflite.ipynb
├─ src/
│  ├─ data/          # download, preprocess, tf.data pipelines
│  ├─ models/        # model architectures
│  ├─ training/      # train loop, callbacks
│  ├─ eval/          # metrics, confusion matrix, subgroup bias analysis
│  ├─ inference/     # single-image prediction & serving helpers
│  └─ utils/         # logging, seeding, plotting, path helpers
├─ scripts/          # CLI helpers to run pipeline end-to-end
├─ app/              # optional Streamlit UI
├─ tests/            # smoke/unit tests for pipelines & models
├─ reports/          # your report + figures
├─ experiments/
│  ├─ runs/          # TensorBoard
│  └─ artifacts/     # saved models, label maps
└─ demo/             # 5-min demo video script, thumbnails
```

## Quickstart

1. **Create environment (Windows, CPU-only TensorFlow recommended if GPU drivers are not configured):**
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Place dataset(s)** into `data/raw/` (see `data/README.md`).

3. **Preprocess & split:**
   ```bash
   python scripts/make_dataset.py --config configs/default.yaml
   ```

4. **Train baseline:**
   ```bash
   python scripts/train.py --config configs/model/baseline_cnn.yaml
   # or try a transfer model:
   python scripts/train.py --config configs/model/mobilenetv2.yaml
   ```

5. **Evaluate & bias analysis:**
   ```bash
   python scripts/evaluate.py --checkpoint experiments/artifacts/model.keras
   ```

6. **Run the demo app (optional):**
   ```bash
   streamlit run app/streamlit_app.py
   ```

## Deliverables Checklist (map to brief)

- **Jupyter Notebook** with all outputs saved (training logs, plots, confusion matrix).
- **Working Keras/TensorFlow model** (`experiments/artifacts/model.keras`).
- **Report** (see `reports/Report_Structure.md`) with sections: intro, problem analysis, dataset, network, training/eval, testing, additional features, discussion & conclusions, lessons learned, limitations, references.
- **5‑minute demo video** outline in `demo/`.

## Reproducibility

- Deterministic seeds in `src/utils/seed.py`.
- Config‑driven runs via YAML.
- TensorBoard logs in `experiments/runs/`.

## Notes (Windows / TensorFlow)

If you encounter DLL errors on Windows, prefer **CPU‑only TensorFlow** (`tensorflow==2.15.0`) and **Python 3.10**. Ensure Visual C++ Redistributable is installed. Consider `pip install --upgrade --force-reinstall tensorflow==2.15.0` when environment mismatch occurs.

---

Happy building!
