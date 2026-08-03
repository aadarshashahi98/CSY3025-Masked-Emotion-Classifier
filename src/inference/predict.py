from PIL import Image
import numpy as np, tensorflow as tf

def predict_image(path: str, model_path: str = 'experiments/artifacts/model.keras', img_size=(224,224)):
    model = tf.keras.models.load_model(model_path)
    im = Image.open(path).convert('RGB').resize(img_size)
    x = np.array(im)[None] / 255.0
    probs = model.predict(x, verbose=0)[0]
    cls = int(probs.argmax())
    return {'class_index': cls, 'probs': probs.tolist()}
