from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

def make_callbacks(checkpoint_path: str, monitor: str = "val_accuracy", patience: int = 5):
    return [
        EarlyStopping(monitor=monitor, patience=patience, restore_best_weights=True),
        ModelCheckpoint(checkpoint_path, monitor=monitor, save_best_only=True)
    ]
