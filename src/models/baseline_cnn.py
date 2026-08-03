from tensorflow.keras import layers, models, regularizers

def build(input_shape=(224,224,3), num_classes=5, dropout=0.3, l2=1e-4):
    x = inputs = layers.Input(shape=input_shape)
    for f in [32, 64, 128]:
        x = layers.Conv2D(f, 3, padding='same', activation='relu', kernel_regularizer=regularizers.l2(l2))(x)
        x = layers.MaxPool2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return models.Model(inputs, outputs, name="baseline_cnn")
