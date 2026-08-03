# MVC Overlay

This folder shows a clear **Model–View–Controller** separation on top of the existing codebase.

- **Model (M):** Keras architectures and saved checkpoints.
  - Source of truth: `src/models/*`, `experiments/artifacts/*`.
- **View (V):** UI and presentation layers for users and for the report/demo.
  - Streamlit app in `mvc/views/streamlit_app.py` (wraps controller calls).
  - Notebooks in `/notebooks` also serve as views (EDA, training curves, confusion matrix).
- **Controller (C):** Orchestration and application logic that wires data → model → view.
  - Training/inference controllers in `mvc/controllers/*` call into `src/` modules.
  - Optional FastAPI `api.py` exposes `/predict` for external clients.

> You can keep using the original scripts (`scripts/*.py`). These controllers just make the MVC story explicit for the report and demo.
