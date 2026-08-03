import numpy as np, tensorflow as tf, itertools
from sklearn.metrics import classification_report, confusion_matrix

def evaluate(model_path: str, dataset):
    model = tf.keras.models.load_model(model_path)
    y_true, y_pred = [], []
    for images, labels in dataset:
        probs = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(probs, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))
    print(classification_report(y_true, y_pred))
    print(confusion_matrix(y_true, y_pred))
