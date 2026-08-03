from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

def build(input_shape=(224,224,3), num_classes=5, train_base=False, dropout=0.2):
    base = MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base.trainable = train_base
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return models.Model(base.input, outputs, name="mobilenetv2_head")
