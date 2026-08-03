"""Data preprocessing utilities: face detection, optional mask synthesis, and train/val/test split."""
from pathlib import Path

def build_processed_dataset(raw_dir: str, processed_dir: str, img_size=(224,224), synthesize_masks=True,
                            val_split=0.15, test_split=0.15):
    # TODO: implement face crop, optional mask overlay, and deterministic stratified splits
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    return True
