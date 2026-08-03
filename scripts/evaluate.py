import argparse, tensorflow as tf
from src.data.datamodule import make_datasets
from src.eval.evaluate import evaluate

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="experiments/artifacts/model.keras")
    ap.add_argument("--processed_dir", default="data/processed")
    ap.add_argument("--img_size", default="224,224")
    args = ap.parse_args()

    img_size = tuple(map(int, args.img_size.split(",")))
    _, _, test_ds = make_datasets(args.processed_dir, img_size=img_size)
    evaluate(args.checkpoint, test_ds)
