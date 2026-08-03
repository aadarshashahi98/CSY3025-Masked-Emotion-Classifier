"""Controller: training orchestrator that pulls config, builds datasets and trains the model."""
import yaml
from src.training.train import run_train

def train_from_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model = run_train(cfg)
    return model
