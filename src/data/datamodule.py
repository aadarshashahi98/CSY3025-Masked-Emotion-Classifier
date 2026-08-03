import tensorflow as tf

def make_datasets(processed_dir: str, img_size=(224,224), batch_size=32, shuffle_buffer=1000):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        f"{processed_dir}/train", image_size=img_size, label_mode="categorical", batch_size=batch_size, shuffle=True
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        f"{processed_dir}/val", image_size=img_size, label_mode="categorical", batch_size=batch_size, shuffle=False
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        f"{processed_dir}/test", image_size=img_size, label_mode="categorical", batch_size=batch_size, shuffle=False
    )
    return train_ds, val_ds, test_ds
