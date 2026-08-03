import yaml, argparse, tensorflow as tf
from src.utils.seed import set_global_seed
from src.data.datamodule import make_datasets
from src.models import baseline_cnn, mobilenetv2
from src.training.callbacks import make_callbacks

MODELS = {
    "baseline_cnn": baseline_cnn.build,
    "mobilenetv2": mobilenetv2.build,
}

def run_train(cfg):
    set_global_seed( cfg.get("seed", 42) )
    img_size = tuple(cfg.get("img_size", [224,224]))
    num_classes = cfg.get("num_classes", 5)

    # data
    processed_dir = cfg.get("data", {}).get("processed_dir", "data/processed")
    batch_size = cfg.get("train", {}).get("batch_size", 32)
    train_ds, val_ds, _ = make_datasets(processed_dir, img_size, batch_size)

    # model
    mcfg = cfg.get("model", {})
    model_name = mcfg.get("name", "baseline_cnn")
    build_fn = MODELS[ model_name ]
    model = build_fn(input_shape=img_size+(3,), num_classes=num_classes, **{k:v for k,v in mcfg.items() if k!="name"})

    # compile
    opt_name = cfg.get("optimizer", {}).get("name","adam")
    lr = float(cfg.get("optimizer", {}).get("lr", 5e-4))
    optimizer = tf.keras.optimizers.get({"class_name": opt_name, "config": {"learning_rate": lr}})
    loss = cfg.get("loss", "categorical_crossentropy")
    metrics = cfg.get("metrics", ["accuracy"])
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)

    # train
    epochs = cfg.get("train", {}).get("epochs", 20)
    callbacks = make_callbacks(
        cfg.get("callbacks", {}).get("checkpoint", {}).get("filepath", "experiments/artifacts/model.keras"),
        cfg.get("callbacks", {}).get("early_stopping", {}).get("monitor","val_accuracy"),
        cfg.get("callbacks", {}).get("early_stopping", {}).get("patience",5)
    )
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    return model

def main(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_train(cfg)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)
