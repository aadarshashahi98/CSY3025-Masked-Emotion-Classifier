import argparse, yaml
from src.data.preprocess import build_processed_dataset

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    ok = build_processed_dataset(
        raw_dir=data_cfg.get("raw_dir","data/raw"),
        processed_dir=data_cfg.get("processed_dir","data/processed"),
        img_size=tuple(cfg.get("img_size",[224,224])),
        synthesize_masks=data_cfg.get("synthesize_masks", True),
        val_split=float(data_cfg.get("val_split", 0.15)),
        test_split=float(data_cfg.get("test_split", 0.15)),
    )
    print("Processed dataset built:", ok)
